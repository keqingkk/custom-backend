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

## 框架回归检查

开发框架时可显式开启 `BUILD_TESTING`。此选项同时构建接口示例和测试程序。若要运行 GGML 的算子检查，先在配置 llama.cpp 时启用 `-DLLAMA_BUILD_TESTS=ON` 并编译 `test-backend-ops`，然后再配置本项目。

```sh
cmake -S . -B build-check -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build-check
ctest --test-dir build-check --output-on-failure
```

可选的 `TEST_SCHEDULER` 和 `TEST_CONV_TRANSPOSE_1D` 接受本地插件动态库的完整路径，分别用于调度器集成检查和工作区复用检查。调度器检查需要 `test-backend-ops`。这些检查将指定的库复制到独立目录中加载。
