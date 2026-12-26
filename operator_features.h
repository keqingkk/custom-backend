#pragma once

#include <stdint.h>
#include <stdbool.h>

// Optional export for either plugin ABI. Missing symbols imply no guarantees.
enum custom_op_feature {
    // A supported range job always succeeds on every worker.
    CUSTOM_OP_INFALLIBLE = 1u << 0,
    // GGML's fused F32 RMS_NORM + MUL may replace this implementation.
    CUSTOM_OP_NATIVE_RMS_NORM_MUL = 1u << 1,
    // Permit a custom fusion to replace this operator's callback.
    CUSTOM_OP_ALLOW_CUSTOM_FUSION = 1u << 2,
};

typedef uint32_t (*custom_op_features_fn)(void);

// Optional C export custom_op_allow_fusion. When present its answer replaces
// the blanket custom-fusion flag. It never grants native fusion permission.
struct custom_fusion;
typedef bool (*custom_op_allow_fusion_fn)(const struct custom_fusion * fusion);

#if defined(_WIN32)
#define CUSTOM_FEATURE_EXPORT __declspec(dllexport)
#elif defined(__GNUC__)
#define CUSTOM_FEATURE_EXPORT __attribute__((visibility("default")))
#else
#define CUSTOM_FEATURE_EXPORT
#endif
