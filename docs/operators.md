# 算子插件协议

每个动态库注册一个已有的 GGML 算子枚举。根据插件需要的执行环境选择接口。

| 接口 | 适用场景 | 支持的线程池 |
| --- | --- | --- |
| [custom_op_init](../operator_api.h) | 按逻辑工作范围独立计算 | GGML 和插件 |
| [custom_cpu_kernel_init](../cpu_kernel_api.h) | 依赖 GGML 线程组、同步或共享工作区 | GGML 和插件 |

## 范围插件

参考 [argmax.cpp](../operators/argmax.cpp) 和 [rms_norm.cpp](../operators/rms_norm.cpp)，以 C 链接方式导出 `custom_op_init`，返回静态只读的 `custom_op` 描述符。

| 字段 | 约定 |
| --- | --- |
| `ggml_api_version`、`tensor_size` | 分别填写 `GGML_BACKEND_API_VERSION` 和 `sizeof(ggml_tensor)` |
| `op` | 要接管的 GGML 算子枚举 |
| `supports(dst)` | 判断是否支持张量类型、形状、步长和算子参数。数据可能尚未分配 |
| `get_task_info(dst)` | 返回工作量、最小粒度、对齐要求和并行度上限 |
| `compute(dst, task)` | 计算分配到的范围并返回 `ggml_status` |

`task_info` 中，`total_work` 为零时跳过计算，负数无效。`min_grain`、`alignment` 和 `max_parallelism` 必须为正。工作单位由插件定义。例如两个示例都按行划分，RMSNorm 的一个行号覆盖所有外层切片。

[子图执行器](../graph_executor.cpp)通过 `task_context` 给出左闭右开区间 `[begin, end)` 和正步长 `step`。按 `begin, begin + step, …` 处理工作，不要再按 `worker_id` 二次切分。最小粒度和对齐均为 1 时按线程编号交错划分，其余情况按对齐边界连续划分。两种线程池使用相同规则。

## CPU 内核插件

导出 `custom_cpu_kernel_init`，填写 GGML 版本、张量大小、`sizeof(ggml_compute_params)`、算子枚举、`forward` 和 `plan`。使用 `CUSTOM_CPU_KERNEL(枚举后缀, 前向函数)` 宏可将规划函数设为 `ggml_graph_plan`。使用该宏时需自行链接到宿主当前加载的同一份 `ggml-cpu` 库。切换到支持线程池替换的 CPU 构建时需同步核对插件依赖，不能混用 OpenMP 和非 OpenMP 屏障。

此接口没有按节点匹配的 `supports` 回调。插件必须能处理该枚举下原生 CPU 支持且使用普通宿主存储的所有输入。如果只支持部分类型或布局，请使用范围插件。

后端将同一子图的内核插件节点一起规划。各模块须使用兼容的规划函数。`forward` 接收实际线程编号、线程数、工作区和线程池。所有工作线程都会进入回调，使用屏障时必须保证所有线程按相同顺序到达。工作区随上下文复用，`wsize` 表示本次计划大小，为零时 `wdata` 为空。

## 可选能力声明

两类插件都可以导出 `extern "C" CUSTOM_FEATURE_EXPORT uint32_t custom_op_features()`，返回 [operator_features.h](../operator_features.h) 中标志的按位或。省略时所有标志默认为零。

- `CUSTOM_OP_NATIVE_RMS_NORM_MUL` 允许 GGML 的 F32 融合内核替代本插件。授权按当前节点实际命中的实现判断，未命中的插件不再阻止融合。
- `CUSTOM_OP_ALLOW_CUSTOM_FUSION` 允许[自定义融合内核](fusions.md)替代本插件。也可导出 `extern "C" CUSTOM_FEATURE_EXPORT bool custom_op_allow_fusion(const custom_fusion * fusion)` 逐条判断，返回值覆盖此标志。两种授权相互独立。旧插件未声明新权限时，仍可独立执行。依赖回调副作用的插件应保留默认设置。
- `CUSTOM_OP_INFALLIBLE` 仅适用于范围插件。只有在 `supports` 通过后所有线程的 `compute` 都保证成功时才可声明。后端将省略额外的错误汇总，错误声明可能导致后续节点提前执行。

## 构建与部署

1. 在 `operators/` 下创建自己的 `my_op.cpp` 或 `my_op.c`。仓库默认忽略该目录中的本地插件源码。
2. 在 [CMakeLists.txt](../CMakeLists.txt) 的函数定义之后添加 `add_custom_operator(my_op)`。该函数设置导出宏 `CUSTOM_OP_BUILD` 并链接 `ggml-base`。按需为目标添加额外依赖。
3. 配置后执行 `cmake --build build --target my_op`，产物位于 `build/bin/operators/`。也可直接将兼容的插件放入此目录，重启宿主进程。

## 加载与回退

- 加载器只扫描后端入口同级 `operators/` 下的普通文件，跳过符号链接和子目录。扩展名须与平台匹配，如 `.dll` 或 `.so`。只放入可信插件。
- 同一接口、同一算子枚举按文件名排序，选用首个通过校验的实现。单个库同时导出两个入口时，优先解析 CPU 内核入口。
- 两种线程池都先查询范围插件，再为原生 CPU 支持的节点查询 CPU 内核插件，最后使用原生实现。专用打包缓冲区交给原生实现。
- 回调不得向库外抛出异常，不得释放或长期持有 GGML 张量。计算失败后直接返回错误，避免对原地操作重复计算。
