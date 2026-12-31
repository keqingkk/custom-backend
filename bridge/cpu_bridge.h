#pragma once

#include "../api/threadpool_api.h"
#include "ggml-cpu.h"

// Private interface between CustomCPU and the matching GGML CPU module.
// Only the CPU module knows the layout of the passive execution state.
#define CUSTOM_BRIDGE_ABI_VERSION 1u
#define CUSTOM_BRIDGE_SYMBOL "custom_cpu_bridge_init"

#ifdef __cplusplus
extern "C" {
#endif

struct custom_cpu_bridge {
    ggml_threadpool_t (*create)(int capacity);
    void (*destroy)(ggml_threadpool_t state);
    enum ggml_status (*compute)(ggml_threadpool_t state, struct ggml_cgraph * graph,
                                ggml_abort_callback abort_cb, void * abort_data,
                                custom_run_team run_team, void * pool);
};

typedef const struct custom_cpu_bridge * (*custom_bridge_query)(
    uint32_t bridge_abi, int backend_api, size_t tensor_size, size_t graph_size, size_t params_size);

#ifdef __cplusplus
}
#endif
