# CustomCPU

CustomCPU 是面向 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的 GGML CPU 插件框架。通过动态库可以独立替换算子和线程池，也可以让自己的线程池运行原生算子与插件算子组成的混合子图。默认只构建后端，仓库提供 ArgMax 和 RMSNorm 两个算子接口示例。

## 工作方式

GGML 负责将计算图划分给各个后端。CustomCPU 对收到的每个子图只提交一次。原生算子、范围插件和 CPU 内核插件可以在同一子图里执行，共享实际工作线程组。没有算子插件时也能单独替换线程池。

| 线程池 | 子图如何执行 | 宿主要求 |
| --- | --- | --- |
| GGML 默认线程池 | 内部 CPU 后端执行混合子图 | 普通动态 GGML CPU 后端，可启用 OpenMP |
| 线程池插件 | 插件按子图启动工作线程组，每条线程进入 GGML 原生子图执行函数 | [构建带适配层的 CPU 后端](docs/build.md#启用线程池替换)，关闭 OpenMP |

两条路径使用相同的算子匹配、融合、工作区和中止规则。线程池插件管理线程生命周期和唤醒方式。原生算子保留自己的分块、同步和任务领取逻辑。

**从旧版迁移**　原有的 `schedulers/` 目录和逐算子 `dispatch` 接口已停用。请按[线程池插件协议](docs/threadpools.md)实现 `create`、`run_team` 和 `destroy`。仅使用算子插件时，保持 `threadpools/` 为空即可。

## 快速开始

将 `custom-backend` 与 `llama.cpp` 放在同一目录下。先按[构建指南](docs/build.md)准备支持动态加载的 llama.cpp 和 GGML CPU 后端。以下命令在 `custom-backend` 目录执行。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target ggml-custom
```

将 `GGML_BACKEND_PATH` 指向后端入口文件。下面的命令会列出设备，出现 `CustomCPU` 表示后端已加载。

**Windows · PowerShell**

```powershell
$env:GGML_BACKEND_PATH = '.\build\bin\ggml-custom.dll'
..\llama.cpp\build\bin\llama-cli.exe --list-devices
```

**Linux · Bash**

```bash
export GGML_BACKEND_PATH="$PWD/build/bin/ggml-custom.so"
../llama.cpp/build/bin/llama-cli --list-devices
```

## 接入插件

后端从入口文件所在的目录查找插件。移动入口文件时，请一并保留所需的子目录。

| 相对目录 | 用途 | 开发文档 |
| --- | --- | --- |
| `operators/` | 放置范围插件或依赖 GGML 线程组的 CPU 内核插件 | [算子插件协议](docs/operators.md) |
| `threadpools/` | 放置线程池插件，使用 GGML 默认线程池时保持为空 | [线程池插件协议](docs/threadpools.md) |

只放入可信且与宿主 GGML 版本兼容的动态库。插件在进程首次初始化时加载，更换后需重启进程。重新构建后端会保留目录中已有的插件。

首次计算时，日志中的 `threadpool=ggml-cpu` 和 `threadpool=plugin` 分别表示使用 GGML 线程池和插件线程池。选中线程池插件后，如果缺少兼容的 CPU 适配层或创建线程池失败，后端会报告错误。要验证算子回调是否执行，见[框架回归检查](docs/build.md#框架回归检查)。
