# CustomCPU

CustomCPU 是面向 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的 GGML CPU 插件框架。宿主动态加载 `ggml-custom` 后，由后端发现插件、校验接口并组合执行。你可以独立替换单算子、融合算子、线程池和内存分配器，无需修改 llama.cpp 源码。

## 插件接口与示例

框架提供三套插件协议。仓库中的五个示例演示如何实现和部署这些接口，默认构建只生成后端。

| 插件 | 部署目录 | 匹配范围 | 示例源码 |
| --- | --- | --- | --- |
| [单算子](docs/operators.md) | `operators/` | 一个 GGML 节点 | [argmax.cpp](operators/argmax.cpp)、[rms_norm.cpp](operators/rms_norm.cpp) |
| [融合算子](docs/fusions.md) | `fusions/` | 同一子图内连续的 2～32 个节点 | [norm_mul.cpp](fusions/norm_mul.cpp) |
| [线程池](docs/threadpools.md) | `threadpools/` | 整个子图的工作线程组 | [standard.cpp](threadpools/standard.cpp) |
| [内存分配器](docs/allocators.md) | `allocators/` | 显式指定的权重缓冲区和算子插件共享工作区 | [aligned.cpp](allocators/aligned.cpp) |

- [算子协议](operator_api.h) 的入口为 `custom_operator_init`。单算子和融合算子共用接口，通过 `pattern` 和 `pattern_size` 声明匹配范围。
- [线程池协议](threadpool_api.h) 的入口为 `custom_threadpool_init`。插件通过 `create`、`run_team` 和 `destroy` 管理整个子图的工作线程组。
- [分配器协议](allocator_api.h) 的入口为 `custom_allocator_init`。插件通过 `allocate` 和 `deallocate` 管理内存块，可选的 `create`、`destroy` 管理实例，`get_max_size` 声明单次申请上限。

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

以下命令构建全部五个示例。单算子、融合算子和分配器插件会直接生成在后端入口旁的对应子目录。线程池示例先生成在 `build-examples/threadpools/`，需要时再复制到 `build-examples/bin/threadpools/`。

```sh
cmake -S . -B build-examples -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUSTOM_BACKEND_BUILD_EXAMPLES=ON -DCUSTOM_BACKEND_FUSIONS=norm_mul -DCUSTOM_BACKEND_THREADPOOL=standard -DCUSTOM_BACKEND_ALLOCATOR=aligned
cmake --build build-examples
```

**启用线程池插件前**，请按[线程池构建指南](docs/build.md#启用线程池替换)使用带适配层的 GGML CPU 后端，并关闭 OpenMP。使用普通动态 CPU 后端时，保持运行时的 `threadpools/` 为空即可使用其余插件。

部署后，将 `GGML_BACKEND_PATH` 改为下列目录中的后端入口。Linux 下的动态库扩展名为 `.so`。

```text
build-examples/bin/
├── ggml-custom.dll
├── operators/
│   ├── argmax.dll
│   └── rms_norm.dll
├── fusions/
│   └── norm_mul.dll
├── allocators/
│   └── aligned.dll
└── threadpools/
    └── standard.dll
```

加载器以入口文件所在目录为基准，按文件名排序扫描各插件目录。同一算子、同一融合序列、线程池和分配器分别保留首个通过校验的实现。只部署可信且与宿主兼容的动态库。更换插件后重启宿主，重新构建后端会保留已部署的插件。

启用分配器后，计算设备 `CustomCPU` 仍与原生 CPU 共用默认缓冲区类型。额外的 `CustomCPUStorage` 设备提供插件内存，不执行计算。算子插件申请的共享工作区自动使用分配器。用 `-ot '^blk\.0\.attn_norm\.weight$=CustomCPU'` 可让指定权重也使用它。

## 执行与验证

GGML 负责划分计算图。CustomCPU 对每个非空子图只提交一次，原生节点和插件节点共用工作线程组。执行器在每个起点先尝试自定义融合，再检查原生 `RMS_NORM + MUL` 融合，最后选择单算子插件或原生实现。替代单算子插件前需要得到该插件的授权。

- **线程池**　首次计算时，`threadpool=ggml-cpu` 表示使用默认线程池，`threadpool=plugin` 表示已创建插件线程池。
- **内存分配器**　`loaded allocator aligned` 表示示例已加载。示例在实例销毁时打印普通分配、工作区分配和释放次数。没有显式指定权重且算子无需工作区时，插件可能没有分配请求。
- **算子融合**　启动前设置 `CUSTOM_CPU_FUSION_TRACE=1`，可查看匹配结果和拒绝原因。`executed` 表示融合回调实际执行。
- **回归检查**　按[验证指南](docs/build.md#框架回归检查)检查单算子命中、混合子图、融合回退和中止行为。
