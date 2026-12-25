# 调度器插件协议

GGML 负责划分计算图，调度器只控制 CustomCPU 获得的节点。安装外部调度器会同时改变接管范围和执行方式。

## 默认的子图调度

未加载外部调度器时，CustomCPU 接管范围插件支持的节点和原生 CPU 支持的节点。内部 CPU 后端使用 GGML 的线程池实现，线程池对象由 CustomCPU 独立创建，线程数跟随宿主的 `-t` 和 `-tb` 设置。

[原生调度实现](../native_scheduler.cpp)对每次收到的子图执行以下步骤。

1. 检查可保留的原生融合。若相关插件允许，且相邻的 `RMS_NORM` 和 `MUL` 满足 GGML 的依赖、类型和布局要求，两个节点均交给原生 CPU 融合执行。
2. 为其余匹配的节点生成 `GGML_OP_CUSTOM` 回调，在私有节点数组中替换对应条目。插件写入原始张量，后续节点直接读取。纯原生子图无需替换。
3. 调用一次 `ggml_backend_graph_compute`。GGML 决定子图线程数并同步节点。CPU 内核插件使用完整线程组和预先规划的工作区。范围插件按工作量和并行度上限使用其中一部分线程，其余线程仍参与节点同步。

启动前设置 `GGML_CPU_DISABLE_FUSION=1` 可关闭原生融合。若中间结果有多个使用者或需要单独输出，也会保留独立计算。可能失败的多线程范围插件需要在 GGML 检查中止条件前汇总错误。详见[插件能力声明](operators.md#可选能力声明)。

GPU 分配、缓冲区限制和宿主求值回调仍可能导致分图。CustomCPU 不会合并多次收到的子图。可在启动前设置 `GGML_SCHED_DEBUG=1` 查看外层 GGML 分配的 `SPLIT` 和后端名。

## 开发外部调度器

按 [scheduler_api.h](../scheduler_api.h) 导出 `custom_scheduler_init`，返回静态只读的 `custom_scheduler`。GGML 接口版本和张量大小分别填写 `GGML_BACKEND_API_VERSION`、`sizeof(ggml_tensor)`。

| 回调 | 约定 |
| --- | --- |
| `init(n_threads)` | 创建独立上下文。宿主切换线程数时，后端先销毁旧上下文，再按需初始化 |
| `dispatch(ctx, compute, dst, info)` | 按 `task_info` 分配范围并调用 `compute(dst, &task)`。返回前等待所有任务完成，任一任务失败时返回失败状态 |
| `destroy(ctx)` | 停止并回收工作线程，释放上下文 |

同一上下文的调用按顺序执行，不同上下文可以并发。回调不得向库外抛出异常。调度器不得在 `dispatch` 返回后保留张量和任务描述指针。

### 范围分配

[算子插件](operators.md)定义工作单位，调度器负责切分。每个工作单位必须恰好执行一次，并行度不能超过线程数和 `max_parallelism`。每次回调传入 `task_context{begin, end, step, worker_id, num_workers}`，其中 `worker_id` 从 0 开始，`num_workers` 是实际参与的线程数。

可复用 [task_ranges.h](../task_ranges.h) 中的 `worker_count` 和 `contiguous`。例如，3 个线程连续切分 10 行，可依次分配 `[0, 4)`、`[4, 7)`、`[7, 10)`，步长均为 1。内部切分点须满足 `alignment`，最后一块覆盖尾部。总量小于 `min_grain` 时整块执行。默认调度在对齐和最小粒度均为 1 时使用交错范围，线程 0 将处理第 0、3、6、9 行。

## 构建与启用

1. 创建 `schedulers/my_scheduler.cpp`。该目录下的本地源码默认由 Git 忽略。
2. 在 [CMakeLists.txt](../CMakeLists.txt) 的函数定义之后添加 `add_custom_scheduler(my_scheduler)`。配置后执行 `cmake --build build --target my_scheduler`，产物位于 `build/schedulers/`。
3. 将可信的动态库放入后端入口同级的 `schedulers/`，按默认构建路径即 `build/bin/schedulers/`。保持 `GGML_BACKEND_PATH` 指向后端入口，重启宿主。移出该目录中的调度器并重启即可恢复默认模式。

加载器在注册到算子模块后扫描调度器目录，按文件名排序，选用首个通过校验的实现。外部调度器只能调度范围插件，使用前应确保已部署匹配的范围插件。原生 CPU 内核插件仅在默认模式生效。

首次计算时可从 `scheduler=plugin` 或 `scheduler=ggml-cpu` 日志确认实际路径。若 `init` 返回空指针，后端会尝试通过内部 GGML CPU 后端执行已经分配的子图，外层分配范围保持不变。执行中途失败会直接上报错误。
