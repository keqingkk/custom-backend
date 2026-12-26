# 线程池插件协议

线程池插件负责创建、复用、唤醒和回收工作线程。GGML 继续负责子图划分。CustomCPU 将收到的每个非空子图交给插件一次，原生节点、范围插件和 CPU 内核插件共用这组线程。线程池可独立于算子插件部署。

## 接口

按 [threadpool_api.h](../threadpool_api.h) 导出 `custom_threadpool_init`，返回进程内常驻的只读 `custom_threadpool` 描述符。填写 `CUSTOM_THREADPOOL_ABI_VERSION` 和 `sizeof(struct custom_threadpool)`。插件本身不需要链接 GGML。旧的逐算子分发接口已移除，已有插件需要按下表迁移。

| 回调 | 约定 |
| --- | --- |
| `create(capacity)` | 为一个后端实例创建独立上下文，失败返回空指针。建议此时就准备好所有线程。 |
| `run_team(pool, nth, worker, data)` | 并发调用 `worker(data, ith)`，编号从 0 到 `nth - 1`，每个编号恰好一次。所有回调结束后返回 true。无法启动完整线程组时，在启动任何回调前返回 false。 |
| `destroy(pool)` | 唤醒并回收所有线程，释放上下文。 |

`capacity` 是宿主设置的线程上限。GGML 根据当前子图决定实际人数，满足 `1 <= nth <= capacity`。同一上下文中的调用串行发生，不同上下文可能并发。宿主调整上限时，执行器释放旧上下文，在下一次计算前按新上限创建。不能让异常跨越接口边界。

**所有参与者都必须能同时运行。** 原生算子可能在回调内部多次等待全组到达屏障。串行执行多个编号、并发槽少于 `nth`、重复编号或中途撤销某条工作线程都可能导致死锁或错误结果。允许调用线程承担一个编号。返回后不得继续使用 `worker` 或 `data`。

## 执行路径

1. [执行器](../graph_executor.cpp)优先选择[自定义融合](fusions.md)，再保留符合条件的原生融合。命中插件的计算通过私有数组中的 `GGML_OP_CUSTOM` 代理执行。融合内核和 CPU 内核都由整个实际线程组进入，工作区在提交前规划。
2. [CPU 适配层](../bridge/cpu_bridge.c)用 `ggml_graph_plan` 规划混合子图，准备每个实例独享的工作区、计数器和同步状态，不创建 GGML 后台线程。
3. 插件调用的每个 `worker` 进入 `ggml_graph_compute_thread`。原生算子继续自行分块和领取任务。CPU 内核插件使用整组线程，范围插件按工作量和并行度限制使用部分线程。节点之间仍由 GGML 同步。
4. 计算失败或宿主请求中止时，所有线程按 GGML 的同步规则退出。执行器保留范围插件的错误码，不重算已提交的子图。

在 Linux 上启用 GGML NUMA 策略时，原生工作线程入口可能设置线程亲和性。研究自定义绑核策略时，建议关闭宿主 NUMA 绑核。

## 构建与部署

[standard.cpp](../threadpools/standard.cpp) 演示如何使用条件变量唤醒常驻线程。调用线程担任 0 号工作线程，其余线程按子图实际需要参与。宿主适配层和各平台命令见[构建指南](build.md#启用线程池替换)。

1. 配置时传入 `-DCUSTOM_BACKEND_THREADPOOL=standard` 启用示例。接入自己的 `threadpools/my_pool.cpp` 或 `threadpools/my_pool.c` 时，将 `standard` 换成 `my_pool`。该选项默认留空。
2. 构建对应的同名目标，产物位于构建目录的 `threadpools/`。将需要的一个动态库放到后端入口同级的 `threadpools/` 并重启宿主。源码目录和运行时插件目录相互独立。
3. 加载器按文件名排序，使用首个通过校验的动态库。加载失败或接口不匹配时记录原因并跳过。无有效插件时使用 GGML 默认线程池。
4. 首次计算时，`threadpool=plugin` 表示线程池实例创建成功，`threadpool=ggml-cpu` 表示使用原生实现。有效插件缺少兼容的 CPU 适配层、创建失败或执行失败时直接返回失败。移出插件并重启即可恢复默认线程池。
