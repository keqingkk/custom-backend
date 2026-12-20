# 调度器插件

调度器只控制 CustomCPU 接管的算子。GGML Backend Scheduler 仍负责给计算图分配后端。

## 切换调度器

默认情况下，[原生调度实现](../native_scheduler.cpp)通过独立的 GGML CPU 后端执行 `GGML_OP_CUSTOM` 回调。它复用 GGML 的调度代码，线程池与 llama.cpp 主 CPU 后端各自独立。

项目附带一个使用 C++ 工作线程的[线程池示例](../schedulers/scheduler.cpp)。在 `custom-backend/` 下完成[构建](build.md)后，按平台执行对应命令。

**Windows · PowerShell**

```powershell
Copy-Item .\build\examples\scheduler.dll .\build\bin\schedulers\
```

**Linux · Bash**

```bash
cp build/examples/scheduler.so build/bin/schedulers/
```

保持 `GGML_BACKEND_PATH` 指向 `ggml-custom`。重启程序后，首次执行插件算子时会打印 `scheduler=plugin` 或 `scheduler=ggml-cpu`。移出 `build/bin/schedulers/` 中的调度库并重启即可恢复默认调度。

加载器按文件名排序，选用第一个通过接口校验的调度器。目录中只放可信动态库。没有可用插件或 `init` 返回空指针时使用原生调度。执行中途失败会直接上报错误，避免对原地算子重复计算。

## 开发调度器

新建 `schedulers/my_scheduler.cpp`，在 [CMakeLists.txt](../CMakeLists.txt) 添加 `add_custom_scheduler(my_scheduler)`。运行 `cmake --build build --target my_scheduler`，产物位于 `build/examples/`。

按 [scheduler_api.h](../scheduler_api.h) 导出 `custom_scheduler_init_v1`，返回静态只读的 `custom_scheduler_v1`。版本和张量大小填写 `GGML_BACKEND_API_VERSION`、`sizeof(ggml_tensor)`。

| 回调 | 约定 |
| --- | --- |
| `init(n_threads)` | 创建独立上下文。线程数来自宿主，可能随 `-t`、`-tb` 切换。线程数变化时后端先销毁旧上下文，再按需初始化 |
| `dispatch(ctx, compute, dst, n_tasks)` | 选择实际分片数 `1 <= nth <= n_tasks`。对每个 `ith` 从 0 到 `nth - 1` 各调用一次 `compute(dst, ith, nth)`，等待全部完成。任一分片失败时返回失败状态 |
| `destroy(ctx)` | 停止并回收工作线程，释放上下文 |

同一上下文的调用按顺序执行，不同上下文可以并发。回调不得向库外抛出异常。调度器不得在 `dispatch` 返回后保留张量指针。分片的具体计算范围由[算子插件](operators.md)决定。
