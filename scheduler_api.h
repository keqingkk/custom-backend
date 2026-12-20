#pragma once

#include "operator_api.h"

// Each backend owns a context. No two dispatch calls overlap on the same context.
struct custom_scheduler_v1 {
    int ggml_api_version;
    size_t tensor_size;
    void * (*init)(int n_threads);
    // 1 <= n_tasks <= n_threads. Join all shards before returning, even on error.
    enum ggml_status (*dispatch)(void * context, custom_compute_fn compute,
                                 struct ggml_tensor * dst, int n_tasks);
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
const struct custom_scheduler_v1 * custom_scheduler_init_v1(void);
#ifdef __cplusplus
}
#endif
