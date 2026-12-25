# CustomCPU

CustomCPU 是面向 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的 GGML CPU 插件框架。通过一个动态加载的后端，你可以接入自己的算子或调度器，无需修改 llama.cpp 源码。

仓库提供后端、插件接口和接入文档。插件由使用者自行实现和部署。[argmax.cpp](operators/argmax.cpp) 和 [rms_norm.cpp](operators/rms_norm.cpp) 仅用于演示接口，默认不编译。项目不分发算子库或预编译插件。

## 工作方式

GGML 负责将计算图划分给各个后端。CustomCPU 的执行方式取决于是否启用了调度器插件。

| 模式 | 接管范围 | 执行方式 |
| --- | --- | --- |
| 默认模式 | 范围插件支持的节点和原生 CPU 支持的节点 | 将插件回调与原生节点放入同一子图，一次提交给内部 GGML CPU 后端 |
| 外部调度器 | 范围插件支持的计算节点 | 按节点调用调度器的 `dispatch`，其他计算节点由 GGML 分配给其他后端 |

例如，一个子图按顺序执行 A、B、C，只有 B 使用范围插件。默认模式下，A 和 C 仍执行原生内核，B 通过回调执行。三个节点共用该子图的 GGML 工作线程，依赖关系和节点间同步由 GGML 处理。插件目录为空时也能执行原生 CPU 子图。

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
| `schedulers/` | 放置外部调度器插件，使用默认模式时保持为空 | [调度器插件协议](docs/schedulers.md) |

只放入可信且与宿主 GGML 版本兼容的动态库。插件在进程首次初始化时加载，更换后需重启进程。重新构建后端会保留目录中已有的插件。
