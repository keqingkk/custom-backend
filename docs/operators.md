# 统一算子协议

单算子和融合算子共用 [operator_api.h](../api/operator_api.h)。每个动态库注册一个 `custom_operator`，由模式长度和部署目录区分用途。线程池仍使用独立的 [threadpool_api.h](../api/threadpool_api.h)。

| 模式长度 | 运行时目录 | 示例 |
| --- | --- | --- |
| 1 | `operators/` | [ArgMax](../operators/argmax.cpp)、[RMSNorm](../operators/rms_norm.cpp)、[布局访问示例](../operators/interleave_mul.cpp) |
| 2 到 32 | `fusions/` | [RMSNorm + MUL](../fusions/norm_mul.cpp) |

## 注册与匹配

以 C 链接方式导出 `custom_operator_init(void)`。返回的描述符、名称、模式数组和函数指针在进程内保持有效且不可变。下例假设已经实现 `supports` 和 `forward`。

```cpp
#include "operator_api.h"

bool supports(const operator_context *);
void forward(const ggml_compute_params *, const operator_context *);

extern "C" const custom_operator * custom_operator_init() {
    static const ggml_op pattern[] = {GGML_OP_ADD};
    static const custom_operator api = {
        CUSTOM_OPERATOR_ABI_VERSION, sizeof(custom_operator), GGML_BACKEND_API_VERSION,
        sizeof(ggml_tensor), sizeof(ggml_compute_params),
        "my_add", pattern, 1, 0,
        supports, nullptr, forward, nullptr
    };
    return &api;
}
```

加载器检查协议版本、描述符长度、GGML 后端版本、张量和计算参数大小、非空名称、枚举序列、标志和回调。目录与模式长度必须相符。同一序列只注册按文件名排序首个通过校验的实现，不支持按输入切换同模式的多个动态库。只加载可信插件，变更后重启宿主。

在同一子图的每个起点，先尝试[融合匹配](fusions.md)，再选择单节点实现。插件默认接收标准主机布局。原生专用打包缓冲区保留给原生内核。若需直接访问自定义布局，须声明对应能力并逐个校验输入。未命中时的标准副本和严格模式见[权重布局协议](layouts.md#执行与诊断)。

## 回调约定

`operator_context.nodes` 按图中顺序指向本次匹配的节点，`node_count` 与模式长度相同，`dst` 是最后一个节点。单算子满足 `nodes[0] == dst`。使用标准副本时，执行器提供替换过输入的私有节点。回调应可重入，不得抛出跨库异常，也不能在返回后持有传入的指针。

`ctx->layouts` 是本次调用的只读输入绑定链表，没有自定义布局时为空。通过 `custom_operator_layout(ctx, input)` 按张量指针查询，未绑定时返回空指针。查询和规划阶段只检查描述信息，实际数据及元数据仅在 `forward` 阶段读取。

| 回调 | 约定 |
| --- | --- |
| `supports(ctx)` | 必需。只读查询类型、形状、布局、广播、原地操作和参数。可能多次调用，分图时尚未分配数据。 |
| `plan(ctx, capacity, result)` | 可选。每次匹配单独规划，默认值为 `{0, 1, capacity}`。返回 false 放弃该次匹配。 |
| `forward(params, ctx)` | 必需。实际线程组的每个编号调用一次。只写最终输出、自己的错误状态和约定的工作区。 |
| `allow_fusion(candidate)` | 仅单算子可选。判断是否授权候选融合替代本算子，覆盖统一授权标志。 |

### 工作区与并行度

- `operator_plan.work_size` 是整组线程共享的字节数，`alignment` 必须为正的二次幂。按线程上限 `capacity` 预留足够空间。框架对各节点的需求分别校验，在节点屏障之间复用能满足最大需求的缓冲区。
- `n_tasks` 是给 GGML 图规划器的并行度建议，范围为 1 到 `capacity`。实际 `params->nth` 取决于整张子图和运行环境。即使请求 1 个任务，也可能有多个线程进入回调。以 `params->ith`、`params->nth` 分配工作。
- `params->wsize` 是本节点请求的字节数，零字节时 `wdata` 为空。工作区不保证清零。使用 GGML 屏障时必须链接到宿主实际加载的同一份 CPU 库，所有线程按相同顺序进入屏障，包含没有计算任务的线程。

独立行任务可选用 [task_ranges.h](../api/task_ranges.h) 中的 C++ 工具。范围由插件自己计算，划分规则不属于插件 ABI。以下示例采用 RMSNorm 的交错行分配方式。

```cpp
const task_ranges::task_info info{ctx->dst->ne[1], 1, 1, GGML_MAX_N_THREADS};
const auto task = task_ranges::partition(info, params->ith, params->nth);
for (int64_t row = task.begin; row < task.end; row += task.step) {
    // 计算当前行。
}
```

四个字段依次为逻辑工作量、最小粒度、切分点对齐和并行度上限。最小粒度与对齐均为 1 时交错划分，其他情况连续划分。未参与计算的线程获得空范围。需要内部同步的算子可直接使用整个线程组。

### 错误与授权

在普通 `forward` 调用中，`ctx->status` 指向本线程的局部状态，初始值为 `GGML_STATUS_SUCCESS`。失败时写入 `*ctx->status = GGML_STATUS_FAILED`，仍须完成必要的线程同步。执行器在 GGML 检查中止前汇总错误，返回首个记录的失败，不重算已提交的子图。查询和规划阶段的 `status` 为空。

| 标志 | 适用范围 | 含义 |
| --- | --- | --- |
| `CUSTOM_OP_INFALLIBLE` | 全部 | 保证所有工作线程都成功，省略额外错误汇总，`forward` 的 `status` 也为空 |
| `CUSTOM_OP_SUPPORT_LAYOUT` | 全部 | 允许直接访问自定义布局，`supports` 必须确认每个绑定输入的格式和版本 |
| `CUSTOM_OP_NATIVE_RMS_NORM_MUL` | 单算子 | 允许原生 F32 融合内核替代该实现 |
| `CUSTOM_OP_ALLOW_CUSTOM_FUSION` | 单算子 | 允许自定义融合替代该实现 |
| `CUSTOM_OP_ALLOW_EXACT_ALIAS` | 融合 | 允许外部输入和最终输出完全重叠，具体输入仍须在 `supports` 中核对 |

## 构建

在 `operators/` 或 `fusions/` 下提供 C 或 C++ 源文件，分别使用 `CUSTOM_BACKEND_OPERATORS` 或 `CUSTOM_BACKEND_FUSIONS` 指定不带扩展名的文件名。CMake 配置导出宏 `CUSTOM_OPERATOR_BUILD` 并链接 `ggml-base`。详见[构建指南](build.md)。
