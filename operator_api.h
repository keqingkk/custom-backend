#pragma once

#include "ggml-backend-impl.h"

// One call per shard, with 0 <= ith < nth. Callbacks must not throw.
typedef enum ggml_status (*custom_compute_fn)(struct ggml_tensor * dst, int ith, int nth);

struct custom_op_v2 {
    int ggml_api_version;
    size_t tensor_size;
    enum ggml_op op;
    int n_tasks; // positive upper bound, or GGML_N_TASKS_MAX
    bool (*supports)(const struct ggml_tensor * dst);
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
const struct custom_op_v2 * custom_op_init_v2(void);

#ifdef __cplusplus
}
#endif
