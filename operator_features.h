#pragma once

#include <stdint.h>

// Optional export for either plugin ABI. Missing symbols imply no guarantees.
enum custom_op_feature {
    // A supported range job always succeeds on every worker.
    CUSTOM_OP_INFALLIBLE = 1u << 0,
    // GGML's fused F32 RMS_NORM + MUL may replace this implementation.
    CUSTOM_OP_NATIVE_RMS_NORM_MUL = 1u << 1,
};

typedef uint32_t (*custom_op_features_fn)(void);

#if defined(_WIN32)
#define CUSTOM_FEATURE_EXPORT __declspec(dllexport)
#elif defined(__GNUC__)
#define CUSTOM_FEATURE_EXPORT __attribute__((visibility("default")))
#else
#define CUSTOM_FEATURE_EXPORT
#endif
