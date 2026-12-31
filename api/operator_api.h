#pragma once

#include "layout_api.h"
#include "ggml-cpu/ggml-cpu-impl.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CUSTOM_OPERATOR_ABI_VERSION 3u
#define CUSTOM_OPERATOR_MAX_NODES 32
#define CUSTOM_OPERATOR_SYMBOL "custom_operator_init"

enum custom_operator_flag {
    // No worker can fail. Skip the extra rendezvous before GGML checks abort.
    CUSTOM_OP_INFALLIBLE = 1u << 0,
    // Single-node permissions, independent of each other.
    CUSTOM_OP_NATIVE_RMS_NORM_MUL = 1u << 1,
    CUSTOM_OP_ALLOW_CUSTOM_FUSION = 1u << 2,
    // Fused kernels must also validate the particular aliased source in supports.
    CUSTOM_OP_ALLOW_EXACT_ALIAS = 1u << 3,
    // supports must validate every bound input, including format and version.
    CUSTOM_OP_SUPPORT_LAYOUT = 1u << 4,
};

struct operator_context {
    // Logical graph nodes. Only dst->data may be written. For a single
    // operator nodes[0] == dst. A fusion must not read intermediate results.
    const struct ggml_tensor * const * nodes;
    int node_count;
    struct ggml_tensor * dst;

    // Worker-local, initially SUCCESS. Only present in fallible forward calls.
    // Report an error here and still complete all required team barriers.
    enum ggml_status * status;

    // NULL for standard inputs. Data and metadata may only be read in forward.
    // Each binding identifies an input by pointer, including in fused chains.
    // A restored input is a standard tensor in a private copy of the consumer.
    const struct layout_binding * layouts;
};

static inline const struct layout_view * custom_operator_layout(
        const struct operator_context * ctx, const struct ggml_tensor * input) {
    for (const struct layout_binding * b = ctx->layouts; b; b = b->next) {
        if (b->tensor == input) return b->view;
    }
    return NULL;
}

struct operator_plan {
    size_t work_size;  // shared bytes, sufficient for the entire team
    size_t alignment;  // positive power of two
    int n_tasks;       // graph planning hint only. Actual nth may be larger.
};

struct custom_operator {
    uint32_t abi_version;
    size_t struct_size;
    int ggml_api_version;
    size_t tensor_size;
    size_t params_size;

    const char * name;
    const enum ggml_op * pattern;
    int pattern_size;  // 1 in operators/, 2..CUSTOM_OPERATOR_MAX_NODES in fusions/
    uint32_t flags;

    // Metadata only. supports may be queried before storage is allocated.
    bool (*supports)(const struct operator_context * ctx);
    // Optional. Starts at {0, 1, capacity}. False declines before execution.
    bool (*plan)(const struct operator_context * ctx, int capacity, struct operator_plan * plan);
    // All workers enter once with the actual graph team (1 <= nth <= capacity).
    void (*forward)(const struct ggml_compute_params * params, const struct operator_context * ctx);
    // Optional, single-node only. Overrides CUSTOM_OP_ALLOW_CUSTOM_FUSION.
    bool (*allow_fusion)(const struct custom_operator * candidate);
};

#if defined(_WIN32) && defined(CUSTOM_OPERATOR_BUILD)
__declspec(dllexport)
#elif defined(__GNUC__) && !defined(_WIN32)
__attribute__((visibility("default")))
#endif
const struct custom_operator * custom_operator_init(void);

#ifdef __cplusplus
}
#endif
