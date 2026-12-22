#pragma once

#include "ggml-backend-impl.h"

// All sizes are expressed in the operator's logical work units.
struct task_info {
    int64_t total_work;
    int64_t min_grain;    // minimum units per task unless the entire job is smaller
    int64_t alignment;    // internal split points must be multiples of this value
    int max_parallelism;
};

// Process begin, begin + step, ... strictly below end. A worker may run many tasks.
struct task_context {
    int64_t begin;
    int64_t end;
    int64_t step;
    int worker_id;
    int num_workers;
};

typedef enum ggml_status (*custom_compute_fn)(struct ggml_tensor * dst, const struct task_context * task);

struct custom_op {
    int ggml_api_version;
    size_t tensor_size;
    enum ggml_op op;
    bool (*supports)(const struct ggml_tensor * dst);
    struct task_info (*get_task_info)(const struct ggml_tensor * dst);
    custom_compute_fn compute;
};

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(CUSTOM_OP_BUILD)
__declspec(dllexport)
#elif defined(__GNUC__) && !defined(_WIN32)
__attribute__((visibility("default")))
#endif
const struct custom_op * custom_op_init(void);

#ifdef __cplusplus
}
#endif
