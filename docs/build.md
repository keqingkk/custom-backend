# 构建指南

以下命令在 `custom-backend/` 下执行，假设同级目录中有 `llama.cpp/`。需要 CMake 3.20 或更高版本、Ninja、支持 C11 和 C++17 的编译器。

后端使用 GGML 内部头文件，参考版本为 llama.cpp `dd6b0fadf`。请使用同一份源码和兼容的工具链构建宿主、后端与插件。升级 GGML 后应重新编译并核对插件接口。

## 准备 llama.cpp

开启共享库和后端动态加载。宿主程序需要能找到 `ggml`、`ggml-base` 和 `ggml-cpu` 动态库。

### Windows

使用 PowerShell 和 WinLibs MinGW-w64。以下选项兼顾中文路径和 Windows 资源编译。

```powershell
$tools = Split-Path (Get-Command g++.exe).Source
$env:Path = "$tools;$env:Path"

cmake -S ../llama.cpp -B ../llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF `
    -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_UNITY_BUILD_RELOCATABLE=ON `
    '-DCMAKE_CXX_FLAGS=-D_WIN32_WINNT=0x0A00' '-DCMAKE_RC_FLAGS=--use-temp-file'
cmake --build ../llama.cpp/build --target llama-cli ggml-cpu
```

### Linux

使用 Bash 和 GCC/G++。

```bash
cmake -S ../llama.cpp -B ../llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build ../llama.cpp/build --target llama-cli ggml-cpu
```

## 构建后端

四套对外协议头文件都在 [api/](../api/) 中。本项目的 CMake 目标已包含该目录，单算子和融合算子可以直接包含 [operator_api.h](../api/operator_api.h)。项目外单独编译插件时，请把 `custom-backend/api` 加入头文件搜索路径。建议为不同的插件组合使用独立构建目录，避免加载无关插件。

按[快速开始](../README.md#快速开始)编译 `ggml-custom` 并设置 `GGML_BACKEND_PATH`。使用其他目录时，在配置 CustomCPU 时通过 `-DGGML_DIR=路径` 指定含 `include/` 和 `src/` 的 GGML 源码目录，通过 `-DLLAMA_BUILD_DIR=路径` 指定 llama.cpp 构建目录。

默认构建仅生成后端。`CUSTOM_BACKEND_BUILD_EXAMPLES=ON` 启用 ArgMax 和 RMSNorm 两个单算子示例。融合和线程池示例可以分别通过 `CUSTOM_BACKEND_FUSIONS=norm_mul` 和 `CUSTOM_BACKEND_THREADPOOL=standard` 启用。建议使用独立的构建目录。

```sh
cmake -S . -B build-examples -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUSTOM_BACKEND_BUILD_EXAMPLES=ON
cmake --build build-examples
```

把 `GGML_BACKEND_PATH` 改为 `build-examples/bin/` 下的后端入口文件即可加载同目录下 `operators/` 中的示例。切回原入口文件即可恢复原部署。

自定义单算子使用 `-DCUSTOM_BACKEND_OPERATORS=my_op` 指定 `operators/my_op.cpp` 或同名 C 文件。多个名称以分号分隔。所有算子目标均使用 `CUSTOM_OPERATOR_BUILD` 导出符号，目标名应互不相同。

## 构建权重布局插件

通过 `CUSTOM_BACKEND_LAYOUTS` 指定 `layouts/` 下不带扩展名的 C 或 C++ 文件名，多个名称用分号分隔。构建目标名为 `layout-<名称>`，动态库生成在后端旁的 `layouts/` 子目录。部署与权重选择见[权重布局协议](layouts.md)。

以下命令同时构建布局、单算子和融合算子的接入示例，并启用无需模型的布局回归检查。

```sh
cmake -S . -B build/layout-check -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DCUSTOM_BACKEND_LAYOUTS=interleave -DCUSTOM_BACKEND_OPERATORS=interleave_mul -DCUSTOM_BACKEND_FUSIONS=norm_mul
cmake --build build/layout-check
ctest --test-dir build/layout-check -R "^layout_smoke$" --output-on-failure
```

`layout_smoke` 在隔离目录中加载三个示例，验证非对齐分段写入与读回、单算子和融合算子的数值结果，并从执行日志确认两种回调都直接访问了布局。

## 构建内存分配器

使用普通动态 CPU 宿主即可。以下命令在独立目录构建后端和[对齐分配示例](../allocators/aligned.cpp)。

```sh
cmake -S . -B build-allocator -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUSTOM_BACKEND_ALLOCATOR=aligned
cmake --build build-allocator --target ggml-custom aligned
```

构建目标自动定义 `CUSTOM_ALLOCATOR_BUILD`，插件生成在 `build-allocator/bin/allocators/`。自定义实现使用 `allocators/名称.c` 或 `allocators/名称.cpp`，配置时将 `aligned` 换成对应名称。指向该目录上一级的 `ggml-custom` 入口后重启宿主。示例销毁实例时打印普通分配、工作区分配和释放次数。详见[分配器协议](allocators.md)。

## 构建本地融合插件

下面以仓库中的 [norm_mul.cpp](../fusions/norm_mul.cpp) 为例。按[融合规则](fusions.md)接入自己的实现时，将 `norm_mul` 换成 `fusions/` 下不带扩展名的 C 或 C++ 文件名。可用分号分隔多个名称，各自生成一个动态库。

```sh
cmake -S . -B build-fusion -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCUSTOM_BACKEND_FUSIONS=norm_mul"
cmake --build build-fusion --target ggml-custom norm_mul
```

使用 `build-fusion/bin/` 下的后端入口，融合动态库位于其同级的 `fusions/`。默认不构建融合插件。使用 GGML 线程池时无需额外适配层。自定义线程池仍按下节准备宿主。

## 启用线程池替换

使用默认线程池时跳过本节。自定义线程池需要重新构建 GGML CPU 动态库。下面的配置使用独立构建目录，保留已有的 llama.cpp 和 CustomCPU 部署。命令在 `custom-backend/` 下运行。

[构建适配脚本](../bridge/enable.cmake)只在配置 llama.cpp 时使用。它将 CPU 目标原来的 `ggml-cpu.c` 标为仅供包含，再由 [cpu_bridge.c](../bridge/cpu_bridge.c) 包含该文件，以访问同一编译单元内的工作线程入口。上游源文件保持原样。仅支持动态加载的单一 CPU 目标。必须关闭 OpenMP，让算子内部的屏障使用 GGML 原子同步。

以下命令使用仓库中的 [standard.cpp](../threadpools/standard.cpp)。按[线程池插件协议](threadpools.md)接入自己的实现时，将 `standard` 换成 `threadpools/` 下的文件名（不含扩展名）。已有兼容的插件动态库时，省略 `-DCUSTOM_BACKEND_THREADPOOL=standard` 和构建目标 `standard`，直接将插件复制到 `build-threadpool/bin/threadpools/`。

### Windows 示例

使用前文的 MinGW-w64 环境。

```powershell
$bridge = (Resolve-Path .\bridge\enable.cmake).Path.Replace('\', '/')
cmake -S ../llama.cpp -B ../llama.cpp/build-bridge -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF `
    -DGGML_OPENMP=OFF -DGGML_CPU_ALL_VARIANTS=OFF "-DCMAKE_PROJECT_INCLUDE=$bridge" `
    -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_UNITY_BUILD_RELOCATABLE=ON `
    '-DCMAKE_CXX_FLAGS=-D_WIN32_WINNT=0x0A00' '-DCMAKE_RC_FLAGS=--use-temp-file'
cmake --build ../llama.cpp/build-bridge --target llama-cli ggml-cpu

cmake -S . -B build-threadpool -G Ninja -DCMAKE_BUILD_TYPE=Release `
    "-DLLAMA_BUILD_DIR:PATH=$PWD/../llama.cpp/build-bridge" -DCUSTOM_BACKEND_THREADPOOL=standard
cmake --build build-threadpool --target ggml-custom standard
Copy-Item .\build-threadpool\threadpools\standard.dll .\build-threadpool\bin\threadpools\
$env:GGML_BACKEND_PATH = '.\build-threadpool\bin\ggml-custom.dll'
..\llama.cpp\build-bridge\bin\llama-cli.exe --list-devices
```

### Linux 示例

```bash
cmake -S ../llama.cpp -B ../llama.cpp/build-bridge -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF -DGGML_CPU_ALL_VARIANTS=OFF "-DCMAKE_PROJECT_INCLUDE=$PWD/bridge/enable.cmake" \
    -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build ../llama.cpp/build-bridge --target llama-cli ggml-cpu

cmake -S . -B build-threadpool -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_DIR=../llama.cpp/build-bridge -DCUSTOM_BACKEND_THREADPOOL=standard
cmake --build build-threadpool --target ggml-custom standard
cp build-threadpool/threadpools/standard.so build-threadpool/bin/threadpools/
export GGML_BACKEND_PATH="$PWD/build-threadpool/bin/ggml-custom.so"
../llama.cpp/build-bridge/bin/llama-cli --list-devices
```

列出设备只能确认后端注册。线程池在首次非空子图执行前创建，实际推理时检查 `threadpool=plugin`。使用原生线程池做对照时，从同一套构建的 `bin/threadpools/` 移出插件并重启，保持其他条件一致。

## 框架回归检查

以下检查使用程序生成的张量和计算图，无需加载模型。端到端推理、全词表 logits 对比和模型吞吐量测试需要模型权重。

开发框架时可显式开启 `BUILD_TESTING`。此选项同时构建单算子示例、融合测试探针和测试程序。若要运行 GGML 的算子检查，先在配置 llama.cpp 时启用 `-DLLAMA_BUILD_TESTS=ON` 并编译 `test-backend-ops`，然后再配置本项目。

```sh
cmake -S . -B build-check -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build-check
ctest --test-dir build-check --output-on-failure
```

可将 `TEST_THREADPOOL` 设为线程池插件的完整路径，并让 `LLAMA_BUILD_DIR` 指向带适配层的构建。这样会在独立目录中分别用默认和插件线程池运行子图检查，包括无算子插件、原生矩阵乘法、混合子图、融合、迟到错误、中止和线程数切换。

另有两个可选的单算子插件路径。`TEST_CONV_TRANSPOSE_1D` 用于工作区复用检查。`TEST_MUL_MAT` 在同一子图中串联矩阵乘法插件、原生 SCALE 和 ARGMAX 插件，检查两次不同输入的输出和实际回调记录。

仅 `BUILD_TESTING=ON` 时支持环境变量 `CUSTOM_CPU_TEST_TRACE=1`。每个成功提交的子图会在工作线程返回后打印计算节点数及插件记录，单算子格式为 `节点下标:operator:算子枚举名:实际线程组大小`。即使只由线程 0 计算，记录的仍是整个线程组大小。

融合回调记录为 `末节点下标:fusion:融合名称:线程组大小`。子图回归使用独立目录中的测试探针检查两节点和三节点匹配、原生融合回退、插件否决、对齐要求、输出和共享中间结果。探针写入测试标记，不可用于推理。
