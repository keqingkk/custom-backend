#pragma once

#include "ggml-backend-impl.h"

// One immutable descriptor per operator DLL. Callbacks must not throw.
struct custom_op_v1 {
    int ggml_api_version;
    size_t tensor_size;
    enum ggml_op op;
    bool (*supports)(const struct ggml_tensor * dst);
    enum ggml_status (*compute)(struct ggml_tensor * dst);
};

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(CUSTOM_OP_BUILD)
__declspec(dllexport)
#elif defined(__GNUC__) && !defined(_WIN32)
__attribute__((visibility("default")))
#endif
const struct custom_op_v1 * custom_op_init_v1(void);

#ifdef __cplusplus
}
#endif
