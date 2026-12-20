# 算子插件协议 v2

每个算子动态库必须导出 `custom_op_init_v2`，返回静态只读的 `custom_op_v2` 描述符。接口定义见 [operator_api.h](../operator_api.h)。

## 接口约定

| 字段 | 要求 |
| --- | --- |
| `ggml_api_version` | 填写 `GGML_BACKEND_API_VERSION` |
| `tensor_size` | 填写 `sizeof(ggml_tensor)` |
| `op` | 指定一个已有的 GGML 算子枚举，如 `GGML_OP_SQR` |
| `n_tasks` | 单任务填 `1`，并行任务填正整数上限或 `GGML_N_TASKS_MAX` |
| `supports` | 根据类型、形状、步长和算子参数判断能否处理该节点。此时数据可能尚未分配 |
| `compute(dst, ith, nth)` | 计算第 `ith` 个分片并返回状态。`nth` 是实际分片数，`0 <= ith < nth` |

[调度器](schedulers.md)负责并发执行和等待所有分片完成。算子根据 `ith` 和 `nth` 划分工作，各分片应写入互不重叠的区域。只需执行一次的日志可放在 `ith == 0` 分支中。

`supports` 返回 `false` 时，GGML 可选择其他后端。返回 `true` 表示该节点可以交给插件，最终由 GGML 调度。若 `compute` 失败，后端直接返回错误，不会自动重算。

注册函数和回调不得向库外抛出异常。输入和输出张量由 GGML 管理，插件不得释放或长期持有。

## 示例：逐元素平方

新建 `operators/sqr.cpp`，实现 `GGML_OP_SQR`。本例仅支持连续的 F32 张量。

```cpp
#include "operator_api.h"

static bool supports_sqr(const ggml_tensor * dst) {
    const auto * x = dst->src[0];
    return x && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           ggml_are_same_shape(x, dst) &&
           ggml_is_contiguous(x) && ggml_is_contiguous(dst);
}

static ggml_status compute_sqr(ggml_tensor * dst, int ith, int nth) {
    const auto * x = static_cast<const float *>(dst->src[0]->data);
    auto * y = static_cast<float *>(dst->data);
    const int64_t n = ggml_nelements(dst);
    const int64_t chunk = n / nth;
    const int64_t begin = ith * chunk;
    const int64_t end = (ith + 1 == nth) ? n : begin + chunk;
    for (int64_t i = begin; i < end; ++i) {
        y[i] = x[i] * x[i];
    }
    return GGML_STATUS_SUCCESS;
}

extern "C" const custom_op_v2 * custom_op_init_v2() {
    static const custom_op_v2 op = {
        GGML_BACKEND_API_VERSION, sizeof(ggml_tensor), GGML_OP_SQR, GGML_N_TASKS_MAX,
        supports_sqr, compute_sqr,
    };
    return &op;
}
```

## 构建与测试

在 [CMakeLists.txt](../CMakeLists.txt) 中添加 `add_custom_operator(sqr)`。该函数会设置 Windows 导出宏 `CUSTOM_OP_BUILD`，并将插件输出到 `build/bin/operators/`。

完成[快速开始](../README.md#快速开始)后，在同一终端的 `custom-backend/` 目录下执行以下命令。

```sh
cmake --build build --target sqr
../llama.cpp/build/bin/test-backend-ops test -b CustomCPU -o SQR
```

检查 F32 用例是否通过。其他精度显示 `not supported` 符合本例的支持范围。

## 加载规则

- 加载器仅扫描入口库同级 `operators/` 下的普通文件，跳过子目录和符号链接。扩展名须为小写 `.dll` 或 `.so`。只放入可信插件，替换后重启进程。
- 算子由 `op` 字段识别，文件名可自定。同一枚举有多个实现时，按文件名排序，只注册第一个通过校验的实现。
- 插件与后端应使用同一版本的 GGML 头文件和兼容的工具链。加载器会检查 API 版本和张量大小，升级 llama.cpp 后建议一起重新编译。
