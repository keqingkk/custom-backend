# 算子插件协议

每个算子动态库必须导出 `custom_op_init`，返回静态只读的 `custom_op` 描述符。接口定义见 [operator_api.h](../operator_api.h)。

## 接口约定

| 字段 | 要求 |
| --- | --- |
| `ggml_api_version` | 填写 `GGML_BACKEND_API_VERSION` |
| `tensor_size` | 填写 `sizeof(ggml_tensor)` |
| `op` | 指定一个已有的 GGML 算子枚举，如 `GGML_OP_SQR` |
| `supports` | 根据类型、形状、步长和算子参数判断能否处理该节点。此时数据可能尚未分配 |
| `get_task_info(dst)` | 返回该节点的工作量与切分约束 |
| `compute(dst, task)` | 执行调度器分配的范围并返回状态 |

`task_info` 的四个字段依次为总工作量 `total_work`、每个任务的最小工作量 `min_grain`、切分点对齐单位 `alignment` 和最大并行度 `max_parallelism`。总工作量为零时跳过计算，其余字段必须为正。总量小于最小粒度时整块执行。

工作单位由算子定义。ArgMax 按行计数，并行度上限为 1。RMSNorm 按 `ne[1]` 的行号划分，每个行号覆盖所有外层切片。下面的平方算子按元素计数。

[调度器](schedulers.md)通过 `task_context` 传入左闭右开范围 `[begin, end)` 和正步长 `step`。同一个工作线程可以多次收到任务。按范围计算，勿用 `worker_id` 和 `num_workers` 再次切分。只需执行一次的日志可放在 `task->begin == 0` 分支中。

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

static task_info sqr_tasks(const ggml_tensor * dst) {
    return {ggml_nelements(dst), 1, 1, GGML_MAX_N_THREADS};
}

static ggml_status compute_sqr(ggml_tensor * dst, const task_context * task) {
    const auto * x = static_cast<const float *>(dst->src[0]->data);
    auto * y = static_cast<float *>(dst->data);
    for (int64_t i = task->begin; i < task->end; i += task->step) {
        y[i] = x[i] * x[i];
    }
    return GGML_STATUS_SUCCESS;
}

extern "C" const custom_op * custom_op_init() {
    static const custom_op op = {
        GGML_BACKEND_API_VERSION, sizeof(ggml_tensor), GGML_OP_SQR,
        supports_sqr, sqr_tasks, compute_sqr,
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
