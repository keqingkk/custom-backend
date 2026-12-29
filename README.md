# CustomCPU

CustomCPU 是 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的动态 GGML CPU 后端。通过加载插件，你可以替换单个算子、接管一段连续的算子链，或让自定义线程池执行整个 CPU 子图。三种用法可以独立启用或组合使用。

## 插件接口与示例

单算子和融合算子共用 [operator_api.h](operator_api.h)，统一导出 `custom_operator_init`。线程池使用 [threadpool_api.h](threadpool_api.h)，导出 `custom_threadpool_init`。

| 插件 | 部署目录 | 匹配范围 | 示例源码 |
| --- | --- | --- | --- |
| [单算子](docs/operators.md) | `operators/` | 一个 GGML 节点 | [argmax.cpp](operators/argmax.cpp)、[rms_norm.cpp](operators/rms_norm.cpp) |
| [融合算子](docs/fusions.md) | `fusions/` | 同一子图内连续的 2～32 个节点 | [norm_mul.cpp](fusions/norm_mul.cpp) |
| [线程池](docs/threadpools.md) | `threadpools/` | 整个子图的工作线程组 | [standard.cpp](threadpools/standard.cpp) |

算子插件用 `pattern` 和 `pattern_size` 声明要接管的节点序列。后端通过 `supports` 检查输入，通过可选的 `plan` 获取工作区需求，再由实际线程组调用 `forward`。

## 快速开始

将 `custom-backend/` 与 `llama.cpp/` 放在同一目录下。按[构建指南](docs/build.md)准备启用了动态后端加载的 llama.cpp。以下命令均在 `custom-backend/` 下执行，默认只构建后端。

```sh
cmake -S . -B build-backend -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-backend --target ggml-custom
```

设置 `GGML_BACKEND_PATH` 指向后端入口。设备列表中出现 `CustomCPU` 表示后端已加载。

**Windows · PowerShell**

```powershell
$env:GGML_BACKEND_PATH = '.\build-backend\bin\ggml-custom.dll'
..\llama.cpp\build\bin\llama-cli.exe --list-devices
```

**Linux · Bash**

```bash
export GGML_BACKEND_PATH="$PWD/build-backend/bin/ggml-custom.so"
../llama.cpp/build/bin/llama-cli --list-devices
```

## 构建与部署示例

使用下列命令在独立目录构建四个示例。算子和融合插件会直接生成在后端入口旁的对应子目录。线程池示例先生成在 `build-examples/threadpools/`，需要时再复制到 `build-examples/bin/threadpools/`。

```sh
cmake -S . -B build-examples -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUSTOM_BACKEND_BUILD_EXAMPLES=ON -DCUSTOM_BACKEND_FUSIONS=norm_mul -DCUSTOM_BACKEND_THREADPOOL=standard
cmake --build build-examples
```

**启用线程池插件前**，请按[线程池构建指南](docs/build.md#启用线程池替换)使用带适配层的 GGML CPU 后端，并关闭 OpenMP。仅使用单算子或融合插件时，可使用普通动态 CPU 后端，保持运行时的 `threadpools/` 为空。

全部部署后，将 `GGML_BACKEND_PATH` 改为下列目录中的后端入口。Linux 下的动态库扩展名为 `.so`。

```text
build-examples/bin/
├── ggml-custom.dll
├── operators/
│   ├── argmax.dll
│   └── rms_norm.dll
├── fusions/
│   └── norm_mul.dll
└── threadpools/
    └── standard.dll
```

加载器以入口文件所在目录为基准查找插件。只部署可信且与宿主 GGML 版本兼容的动态库。更换插件后重启宿主，重新构建后端会保留已部署的插件。

## 执行与验证

GGML 负责划分计算图。CustomCPU 对每个非空子图只提交一次，原生节点和插件节点共用工作线程组。执行器在每个起点先尝试自定义融合，再检查原生 `RMS_NORM + MUL` 融合，最后选择单算子插件或原生实现。替代单算子插件前需要得到该插件的授权。

- **线程池**　首次计算时，`threadpool=ggml-cpu` 表示使用默认线程池，`threadpool=plugin` 表示已创建插件线程池。
- **算子融合**　启动前设置 `CUSTOM_CPU_FUSION_TRACE=1`，可查看匹配结果和拒绝原因。`executed` 表示融合回调实际执行。
- **回归检查**　按[验证指南](docs/build.md#框架回归检查)检查单算子命中、混合子图、融合回退和中止行为。
