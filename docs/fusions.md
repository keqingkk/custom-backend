# 算子融合插件协议

一个动态库用一个融合内核替代同一子图里连续的 2 到 32 个计算节点。插件可以单独部署，也可以与两类[单算子插件](operators.md)和两种[线程池](threadpools.md)组合。融合内核由插件提供，框架不拼接已有 DLL 中的计算循环。

## 声明与部署

按 [fusion_api.h](../fusion_api.h) 以 C 链接方式导出 `custom_fusion_init(void)`，返回静态只读的 `custom_fusion`。描述符、名称、模式数组和函数指针在进程内持续有效。回调应可重入，不能跨动态库抛出异常。

| 字段 | 要求 |
| --- | --- |
| `abi_version`、`struct_size` | `CUSTOM_FUSION_ABI_VERSION`、`sizeof(struct custom_fusion)` |
| `ggml_api_version`、`tensor_size`、`params_size` | `GGML_BACKEND_API_VERSION`、`sizeof(struct ggml_tensor)`、`sizeof(struct ggml_compute_params)` |
| `name` | 非空名称，供诊断和授权判断使用 |
| `pattern`、`pattern_size` | 按图中顺序排列的 GGML 算子枚举和个数，上限为 `CUSTOM_FUSION_MAX_NODES` |
| `flags` | 默认填 0。只有能安全处理输入与最终输出完全重合的内核才可声明 `CUSTOM_FUSION_ALLOW_EXACT_ALIAS` |
| `supports`、`plan`、`forward` | 能力判断、可选的工作区规划、整组线程执行 |

完整示例见 [norm_mul.cpp](../fusions/norm_mul.cpp)。该实现接受连续 F32 矩阵和列权重向量，将归一化结果乘以权重后直接写入末节点。下面展示已有 `supports_pair` 和 `forward_pair` 两个回调时的注册方式。

```cpp
#include "fusion_api.h"

bool supports_pair(const fusion_context *);
void forward_pair(const ggml_compute_params *, const fusion_context *);

extern "C" const custom_fusion * custom_fusion_init() {
    static const ggml_op ops[] = {GGML_OP_RMS_NORM, GGML_OP_MUL};
    static const custom_fusion api = {
        CUSTOM_FUSION_ABI_VERSION, sizeof(custom_fusion), GGML_BACKEND_API_VERSION,
        sizeof(ggml_tensor), sizeof(ggml_compute_params),
        "my_norm_mul", ops, 2, 0,
        supports_pair, nullptr, forward_pair
    };
    return &api;
}
```

把源码放在 `fusions/my_norm_mul.cpp` 或同名 C 文件中，按[构建指南](build.md#构建本地融合插件)构建。加载器扫描后端入口同级的 `fusions/`，只加载匹配平台扩展名的普通动态库。更换部署后重启进程。宿主和插件必须使用兼容的 GGML 头文件与工具链。

## 选择规则

执行器从左到右扫描当前子图。每个尚未被消费的起点依次尝试以下路径。

1. 先按文件名顺序查看从该算子开始的不同融合模式。完全相同的枚举序列只注册首个通过接口校验的库，后续重复库会被跳过。同一起点有多个不同长度的模式时，首个匹配且允许执行的模式生效。没有数值优先级或最长匹配。
2. 没有命中自定义融合时，检查 GGML 原生 `RMS_NORM + MUL` 融合。
3. 再依次检查范围插件、CPU 内核插件和原生实现。

选中一条链后，下次扫描从链尾的下一节点开始。融合不会跨越外层分图或分次提交，也不会扩大后端声明支持的单节点范围。任一实际命中的单算子插件均可否决融合。原生节点无须额外授权。

## 普通插件授权

- 自定义融合默认不能跳过普通插件。普通插件可通过 `custom_op_features()` 返回 `CUSTOM_OP_ALLOW_CUSTOM_FUSION` 统一授权。
- 也可以按 [operator_features.h](../operator_features.h) 导出 `custom_op_allow_fusion`。该回调收到候选融合的描述符，返回值覆盖统一授权。可核对模式、名称等信息。授权发生在准备阶段，不能读取尚未生成的计算数据。
- 原生融合单独检查 `CUSTOM_OP_NATIVE_RMS_NORM_MUL`。例如旧插件只声明原生授权时，同一组合的自定义融合会被拒绝，仍可走原生融合。
- 普通算子接口的二进制布局不变。授权针对当前节点会选中的实现，例如范围插件匹配时，同枚举的 CPU 内核插件不参与授权。单算子的 `supports` 可能被多次查询，必须无副作用。

## 计算与内存约定

`fusion_context.nodes` 指向原始节点序列，`node_count` 为序列长度，`dst` 为原始末节点。内核通过原始节点的 `src`、`op_params`、类型、形状和步长理解整条链。输入权重可能位于不同的源槽，插件应自己检查。中间结果不会生成，禁止读取或写入这些中间张量的数据。

- **图约束**　前一节点必须是下一节点的直接输入。中间结果只能被使用一次，不能要求单独输出。缺少使用计数、非计算节点、空张量、链内视图、专用打包存储及不安全重叠会阻止匹配。元数据、任意自定义回调、优化器更新、CPY、SET_ROWS 和 SLEEP 等不作为模式。第一版仅支持无其他副作用、单输出的算子链。
- **外部输入**　链中未由前一个节点提供的源张量是外部输入。执行器连续跳过链内中间节点，期间不会有其他节点写入。最终输出默认不得与外部输入的字节范围重叠。声明精确别名能力时仅放行地址、类型、形状和步长全部相同的情况，插件仍须在 `supports` 中确认具体输入可以安全覆盖。部分重叠一律拒绝。框架不改变外层的内存分配计划。
- **准备阶段**　`supports(ctx)` 仅依据元数据判断类型、布局、参数、广播和输入关系。可选 `plan(ctx, capacity, result)` 从 `{0, 1}` 开始，填写整组共享的字节数和正的二次幂对齐值。按线程上限规划，实际 `nth` 可能更小。任一回调返回 false 或计划无效时放弃候选。工作区分配失败会在提交前返回错误。
- **执行阶段**　私有数组中，中间条目标为 `GGML_OP_NONE`，末节点使用 `GGML_OP_CUSTOM` 代理。原图、原始参数和下游引用保持不变。实际线程组全员进入 `forward(params, ctx)`，每条线程仅使用其负责的范围。所有线程必须按相同顺序进入内核屏障。只允许写入最终输出和本次工作区。不得修改张量元数据或保留回调参数指针。
- **工作区与中止**　工作区按节点边界复用，不保证清零。`wsize` 仅表示本次融合的需求，零字节对应空 `wdata`。需要 GGML 屏障时，链接宿主实际加载的同一份 CPU 库。融合内核一经选中必须能完成计算，`forward` 不返回错误码。整条链作为一步检查宿主中止，执行后不回退重算。

## 开关与诊断

| 启动前的设置 | 效果 |
| --- | --- |
| `CUSTOM_CPU_DISABLE_FUSION=1` | 跳过自定义融合，保留原生融合判断 |
| `GGML_CPU_DISABLE_FUSION=1` | 关闭原生融合，仍可使用自定义融合 |
| `CUSTOM_CPU_FUSION_TRACE=1` | 记录匹配序列的选择、拒绝原因和已返回的融合回调 |

两个禁用开关可以组合。无可用线程池句柄时会跳过自定义融合。日志中的 `selected` 表示选中，`executed` 表示回调实际返回。性能计时应关闭追踪。
