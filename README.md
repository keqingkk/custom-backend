# CustomCPU

CustomCPU 是一个面向 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的 GGML 后端，支持通过动态库替换指定的 CPU 算子，无需修改 llama.cpp 源码。

每个算子插件实现一个 GGML 算子。CustomCPU 默认使用 GGML CPU 调度，也可加载[自定义调度器](docs/schedulers.md)。未覆盖的算子仍可由原生 CPU 后端执行。

## 快速开始

将 `custom-backend` 与 `llama.cpp` 放在同一目录下。首次使用请先按[构建指南](docs/build.md)编译支持动态加载的 llama.cpp。

在 `custom-backend/` 下构建后端和插件。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### Windows · PowerShell

```powershell
$env:GGML_BACKEND_PATH = '.\build\bin\ggml-custom.dll'
..\llama.cpp\build\bin\llama-cli.exe --list-devices
```

### Linux · Bash

```bash
export GGML_BACKEND_PATH="$PWD/build/bin/ggml-custom.so"
../llama.cpp/build/bin/llama-cli --list-devices
```

设备列表中出现 `CustomCPU` 即表示后端已加载。

## 新增算子

1. 参考 [ArgMax](operators/argmax.cpp) 或 [RMSNorm](operators/rms_norm.cpp)，在 `operators/` 下声明工作量、实现范围计算并导出 `custom_op_init`。
2. 在 [CMakeLists.txt](CMakeLists.txt) 中添加 `add_custom_operator(名称)`，名称与源文件名一致，省略 `.cpp`。
3. 运行 `cmake --build build --target 名称`，重启 llama.cpp 即可加载。

已有插件可直接放入 `build/bin/operators/`。详见[插件协议与开发示例](docs/operators.md)。
