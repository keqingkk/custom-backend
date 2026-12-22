#pragma once

#include "operator_api.h"

// Each backend owns a context. No two dispatch calls overlap on the same context.
struct custom_scheduler {
    int ggml_api_version;
    size_t tensor_size;
    void * (*init)(int n_threads);
    // Cover [0, total_work) exactly once. Join all workers before returning, even on error.
    enum ggml_status (*dispatch)(void * context, custom_compute_fn compute,
                                 struct ggml_tensor * dst, const struct task_info * info);
    void (*destroy)(void * context);
};

#ifdef __cplusplus
extern "C" {
#endif
#if defined(_WIN32) && defined(CUSTOM_SCHEDULER_BUILD)
__declspec(dllexport)
#elif defined(__GNUC__) && !defined(_WIN32)
__attribute__((visibility("default")))
#endif
const struct custom_scheduler * custom_scheduler_init(void);
#ifdef __cplusplus
}
#endif
