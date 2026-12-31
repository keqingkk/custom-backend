# CustomCPU

CustomCPU 是面向 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的 GGML CPU 后端，提供四套动态库插件协议。宿主加载 `ggml-custom` 后，后端注册 `CustomCPU` 计算设备，发现并校验插件，在 GGML 划分的子图内组织执行。

后端负责节点匹配、资源生命周期和错误处理。插件负责具体的计算、线程管理、内存分配或权重布局。各类插件可按需部署，无需修改 llama.cpp 源码。

## 插件协议

[api/](api/) 存放公开头文件，[src/](src/) 存放后端实现。单算子与融合算子共用算子协议，按部署目录和节点序列长度区分。

| 协议 | 导出入口 | 部署目录 | 接入范围 |
| --- | --- | --- | --- |
| [算子](api/operator_api.h) | `custom_operator_init` | `operators/`、`fusions/` | [单个节点](docs/operators.md)或[同一子图内连续的 2～32 个节点](docs/fusions.md) |
| [线程池](api/threadpool_api.h) | `custom_threadpool_init` | `threadpools/` | [执行子图的工作线程组](docs/threadpools.md) |
| [内存分配器](api/allocator_api.h) | `custom_allocator_init` | `allocators/` | [插件工作区与指定权重的内存分配和释放](docs/allocators.md) |
| [权重布局](api/layout_api.h) | `custom_layout_init` | `layouts/` | [指定权重的物理存储、逻辑读写和算子访问](docs/layouts.md) |

## 快速开始

将 `custom-backend/` 与 `llama.cpp/` 放在同一目录下。按[构建指南](docs/build.md)准备支持动态后端加载的 llama.cpp。以下命令在 `custom-backend/` 下执行，默认只构建后端。

```sh
cmake -S . -B build/backend -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/backend --target ggml-custom
```

将 `GGML_BACKEND_PATH` 指向后端入口文件。运行设备查询，确认列表中出现 `CustomCPU`。

**Windows · PowerShell**

```powershell
$env:GGML_BACKEND_PATH = '.\build\backend\bin\ggml-custom.dll'
..\llama.cpp\build\bin\llama-cli.exe --list-devices
```

**Linux · Bash**

```bash
export GGML_BACKEND_PATH="$PWD/build/backend/bin/ggml-custom.so"
../llama.cpp/build/bin/llama-cli --list-devices
```

## 接入与部署

1. **实现入口。** 按对应头文件导出 C 接口，返回在模块生命周期内有效的只读描述符。入口名固定，后端在加载时校验 ABI 版本、结构体大小和必需回调。
2. **构建插件。** 例如，在配置时添加 `-DCUSTOM_BACKEND_OPERATORS=argmax`，再执行 `cmake --build build/backend`，即可构建[单算子示例](operators/argmax.cpp)。线程池插件需要按[线程池构建指南](docs/build.md#启用线程池替换)为宿主接入 [CPU 适配层](bridge/)。
3. **部署动态库。** 以 `ggml-custom` 所在目录为基准，将插件放入表中对应的子目录。只加载可信且 ABI 兼容的动态库。目录可以为空，替换插件后需重启宿主。

后端按文件名排序扫描。同一单算子、同一融合序列、同名布局分别采用首个通过校验的实现。线程池和分配器各选用一个。权重布局通过 `-ot` 显式选择，详见[权重路由](docs/layouts.md#注册与路由)。

## 执行与验证

GGML 负责分图，CustomCPU 对每个非空子图提交一次。原生节点和插件节点共用工作线程组。执行器依次尝试自定义融合、原生融合、单算子插件和原生 CPU 实现。已提交的子图发生错误时，后端返回错误，不回退重算。

设备列表只确认后端已注册。要确认插件回调实际执行，可按[框架回归检查](docs/build.md#框架回归检查)运行无需模型的小图测试，或查看[融合追踪](docs/fusions.md#开关与诊断)与[布局追踪](docs/layouts.md#执行与诊断)。
