# CustomCPU

CustomCPU 是一个可由 [llama.cpp](https://github.com/ggml-org/llama.cpp) 动态加载的 GGML CPU 后端。它负责发现和校验插件，在 GGML 分配的子图中匹配算子实现，并将原生节点和插件节点一起提交执行。

## 插件接口

后端提供两套接口。算子插件和线程池插件可以独立部署，也可以组合使用。

| 接口 | 动态库入口 | 部署目录 | 用途 |
| --- | --- | --- | --- |
| [算子](operator_api.h) | `custom_operator_init` | `operators/` | 匹配一个 GGML 节点 |
| [算子](operator_api.h) | `custom_operator_init` | `fusions/` | 匹配同一子图内连续的 2～32 个节点 |
| [线程池](threadpool_api.h) | `custom_threadpool_init` | `threadpools/` | 为整个子图提供工作线程组 |

单算子与融合算子都返回 `custom_operator` 描述符，用 `pattern` 和 `pattern_size` 声明匹配范围。后端通过 `supports` 查询输入支持情况，通过可选的 `plan` 获取工作区需求，再由实际线程组调用 `forward`。融合还需通过依赖关系、内存重叠和插件授权检查。

**升级提示**　旧版算子动态库与统一接口不兼容。请先阅读[迁移说明](#从旧版本迁移)，在独立目录中重新构建。

## 示例源码

| 插件类型 | 示例源码 | 接入要点 | 开发文档 |
| --- | --- | --- | --- |
| 单算子 | [argmax.cpp](operators/argmax.cpp) | 声明单任务需求，处理实际线程组大于一个线程的情况 | [算子协议](docs/operators.md) |
| 单算子 | [rms_norm.cpp](operators/rms_norm.cpp) | 检查输入类型、使用范围划分工具、声明融合授权 | [算子协议](docs/operators.md) |
| 融合算子 | [norm_mul.cpp](fusions/norm_mul.cpp) | 注册 `RMS_NORM → MUL` 模式，读取原始节点并写入末节点输出 | [融合规则](docs/fusions.md) |
| 线程池 | [standard.cpp](threadpools/standard.cpp) | 实现 `create`、`run_team` 和 `destroy` | [线程池协议](docs/threadpools.md) |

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

## 从旧版本迁移

1. **算子插件**　原范围算子、CPU 内核和融合插件都改用 [operator_api.h](operator_api.h)，导出 `custom_operator_init`。将输入检查、工作区规划、计算回调和能力标志迁入同一描述符，详见[算子迁移指南](docs/operators.md#构建与迁移)。
2. **构建与部署**　重新编译后端和算子插件。只使用新入口的动态库，按模式长度放入对应目录。加载器会跳过缺少入口或 ABI 校验失败的库。保留旧部署时，请让 `GGML_BACKEND_PATH` 指向新目录中的后端入口。
3. **线程池插件**　`threadpool_api.h` 保持不变。由于 CPU 适配层入口已更名为 `custom_cpu_bridge_init`，使用自定义线程池时需[重新构建带适配层的 GGML CPU 后端](docs/build.md#启用线程池替换)。使用默认线程池时可跳过此步骤。
