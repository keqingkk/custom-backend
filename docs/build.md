# 构建与测试

以下命令均在 `custom-backend/` 下执行，假设 llama.cpp 位于 `../llama.cpp/`。需要 CMake 3.20+、Ninja 和支持 C++17 的编译器。

参考版本为 llama.cpp `dd6b0fadf`。Windows x64 已验证，Linux x86-64 尚未实测。跨平台构建时请使用各自的构建目录。

## Windows

使用 PowerShell 和 WinLibs MinGW-w64。以下命令优先使用 WinLibs 自带的 CMake，并包含中文路径和资源编译的兼容选项。

```powershell
$tools = Split-Path (Get-Command g++.exe).Source
$env:Path = "$tools;$env:Path"

cmake -S ../llama.cpp -B ../llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF `
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_USE_PREBUILT_UI=OFF `
    -DCMAKE_UNITY_BUILD_RELOCATABLE=ON '-DCMAKE_CXX_FLAGS=-D_WIN32_WINNT=0x0A00' '-DCMAKE_RC_FLAGS=--use-temp-file'
cmake --build ../llama.cpp/build --target llama-cli test-backend-ops ggml-cpu -j 8
```

## Linux

使用 Bash 和 GCC/G++。

```bash
cmake -S ../llama.cpp -B ../llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build ../llama.cpp/build --target llama-cli test-backend-ops ggml-cpu -j 8
```

## 构建并验证 CustomCPU

按[快速开始](../README.md#快速开始)构建 CustomCPU 并设置 `GGML_BACKEND_PATH`。该变量指向后端入口库，入口库自动扫描同级的 `operators/` 目录。

后端链接同一套 llama.cpp 的 `ggml` 和 `ggml-base`。原生调度需要宿主加载 `ggml-cpu`。线程数随 llama.cpp 的 `-t` 和 `-tb` 设置切换，详见[调度器指南](schedulers.md)。

编译完成后可运行任务范围、ArgMax、RMSNorm 和调度器插件测试，无需模型文件。调度器测试使用独立目录，不改变当前部署。

```sh
ctest --test-dir build --output-on-failure
```

如果 CTest 找不到测试，请先确认 `../llama.cpp/build/bin/` 中已有 `test-backend-ops`，再重新配置 CustomCPU。新增插件的测试方法见[开发示例](operators.md#构建与测试)。
