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

按[快速开始](../README.md#快速开始)编译 `ggml-custom` 并设置 `GGML_BACKEND_PATH`。使用其他目录时，在配置 CustomCPU 时通过 `-DGGML_DIR=路径` 指定含 `include/` 和 `src/` 的 GGML 源码目录，通过 `-DLLAMA_BUILD_DIR=路径` 指定 llama.cpp 构建目录。

默认构建仅生成后端。需要编译两个接口示例时，建议使用单独的构建目录。

```sh
cmake -S . -B build-examples -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUSTOM_BACKEND_BUILD_EXAMPLES=ON
cmake --build build-examples
```

把 `GGML_BACKEND_PATH` 改为 `build-examples/bin/` 下的后端入口文件即可加载同目录下 `operators/` 中的示例。切回原入口文件即可恢复原部署。

## 启用线程池替换

使用默认线程池时跳过本节。自定义线程池需要重新构建 GGML CPU 动态库。下面的配置使用独立构建目录，保留已有的 llama.cpp 和 CustomCPU 部署。命令在 `custom-backend/` 下运行。

[构建适配脚本](../bridge/enable.cmake)只在配置 llama.cpp 时使用。它将 CPU 目标原来的 `ggml-cpu.c` 标为仅供包含，再由 [cpu_bridge.c](../bridge/cpu_bridge.c) 包含该文件，以访问同一编译单元内的工作线程入口。上游源文件保持原样。仅支持动态加载的单一 CPU 目标。必须关闭 OpenMP，让算子内部的屏障使用 GGML 原子同步。

以下命令假设已按[线程池插件协议](threadpools.md)提供本地源码 `threadpools/my_pool.cpp` 或 `threadpools/my_pool.c`。将 `my_pool` 换成自己的文件名（不含扩展名）。已有兼容的插件动态库时，省略 `-DCUSTOM_BACKEND_THREADPOOL=my_pool` 和构建目标 `my_pool`，直接将插件复制到 `build-pool/bin/threadpools/`。

### Windows 示例

使用前文的 MinGW-w64 环境。

```powershell
$bridge = (Resolve-Path .\bridge\enable.cmake).Path.Replace('\', '/')
cmake -S ../llama.cpp -B ../llama.cpp/build-pool -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF `
    -DGGML_OPENMP=OFF -DGGML_CPU_ALL_VARIANTS=OFF "-DCMAKE_PROJECT_INCLUDE=$bridge" `
    -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_UNITY_BUILD_RELOCATABLE=ON `
    '-DCMAKE_CXX_FLAGS=-D_WIN32_WINNT=0x0A00' '-DCMAKE_RC_FLAGS=--use-temp-file'
cmake --build ../llama.cpp/build-pool --target llama-cli ggml-cpu

cmake -S . -B build-pool -G Ninja -DCMAKE_BUILD_TYPE=Release `
    "-DLLAMA_BUILD_DIR:PATH=$PWD/../llama.cpp/build-pool" -DCUSTOM_BACKEND_THREADPOOL=my_pool
cmake --build build-pool --target ggml-custom my_pool
Copy-Item .\build-pool\threadpools\my_pool.dll .\build-pool\bin\threadpools\
$env:GGML_BACKEND_PATH = '.\build-pool\bin\ggml-custom.dll'
..\llama.cpp\build-pool\bin\llama-cli.exe --list-devices
```

### Linux 示例

```bash
cmake -S ../llama.cpp -B ../llama.cpp/build-pool -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF -DGGML_CPU_ALL_VARIANTS=OFF "-DCMAKE_PROJECT_INCLUDE=$PWD/bridge/enable.cmake" \
    -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build ../llama.cpp/build-pool --target llama-cli ggml-cpu

cmake -S . -B build-pool -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_DIR=../llama.cpp/build-pool -DCUSTOM_BACKEND_THREADPOOL=my_pool
cmake --build build-pool --target ggml-custom my_pool
cp build-pool/threadpools/my_pool.so build-pool/bin/threadpools/
export GGML_BACKEND_PATH="$PWD/build-pool/bin/ggml-custom.so"
../llama.cpp/build-pool/bin/llama-cli --list-devices
```

列出设备只能确认后端注册。线程池在首次非空子图执行前创建，实际推理时检查 `threadpool=plugin`。使用原生线程池做对照时，从同一套构建的 `bin/threadpools/` 移出插件并重启，保持其他条件一致。

## 框架回归检查

开发框架时可显式开启 `BUILD_TESTING`。此选项同时构建接口示例和测试程序。若要运行 GGML 的算子检查，先在配置 llama.cpp 时启用 `-DLLAMA_BUILD_TESTS=ON` 并编译 `test-backend-ops`，然后再配置本项目。

```sh
cmake -S . -B build-check -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build-check
ctest --test-dir build-check --output-on-failure
```

可将 `TEST_THREADPOOL` 设为线程池插件的完整路径，并让 `LLAMA_BUILD_DIR` 指向带适配层的构建。这样会在独立目录中分别用默认和插件线程池运行子图检查，包括无算子插件、原生矩阵乘法、混合子图、融合、迟到错误、中止和线程数切换。

另有两个可选的 CPU 内核插件路径。`TEST_CONV_TRANSPOSE_1D` 用于工作区复用检查。`TEST_MUL_MAT` 在同一子图中串联矩阵乘法内核插件、原生 SCALE 和 ARGMAX 范围插件，检查两次不同输入的输出和实际回调记录。

仅 `BUILD_TESTING=ON` 时支持环境变量 `CUSTOM_CPU_TEST_TRACE=1`。每个成功提交的子图会在工作线程返回后打印计算节点数及插件记录，格式为 `节点下标:插件类别:算子:线程组大小`。范围插件记录实际参与人数，CPU 内核插件记录传入的线程组大小。
