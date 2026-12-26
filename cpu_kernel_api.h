#pragma once

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu/ggml-cpu-impl.h"

// All workers in the GGML team call forward. Some kernels use barriers inside
// the operation, so both pool implementations must supply the complete team.
struct custom_cpu_kernel {
    int ggml_api_version;
    size_t tensor_size;
    size_t params_size;
    enum ggml_op op;
    void (*forward)(const struct ggml_compute_params *, struct ggml_tensor *);
    struct ggml_cplan (*plan)(const struct ggml_cgraph *, int, struct ggml_threadpool *);
};

#ifdef __cplusplus
extern "C" {
#endif
#if defined(_WIN32) && defined(CUSTOM_OP_BUILD)
__declspec(dllexport)
#elif defined(__GNUC__) && !defined(_WIN32)
__attribute__((visibility("default")))
#endif
const struct custom_cpu_kernel * custom_cpu_kernel_init(void);
#ifdef __cplusplus
}
#endif

#define CUSTOM_CPU_KERNEL(OP, FORWARD)                                           \
    const struct custom_cpu_kernel * custom_cpu_kernel_init(void) {               \
        static const struct custom_cpu_kernel kernel = {                         \
            GGML_BACKEND_API_VERSION, sizeof(struct ggml_tensor),                 \
            sizeof(struct ggml_compute_params), GGML_OP_##OP, FORWARD, ggml_graph_plan \
        };                                                                        \
        return &kernel;                                                           \
    }
