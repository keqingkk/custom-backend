#pragma once

#include "ggml-backend-impl.h"
#include "ggml-cpu/ggml-cpu-impl.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CUSTOM_FUSION_ABI_VERSION 1u
#define CUSTOM_FUSION_MAX_NODES 32

enum custom_fusion_flag {
    // Also require supports() to check the particular aliased input(s).
    CUSTOM_FUSION_ALLOW_EXACT_ALIAS = 1u << 0,
};

struct fusion_context {
    // Original nodes in graph order. Intermediate outputs are not materialized.
    const struct ggml_tensor * const * nodes;
    int node_count;
    struct ggml_tensor * dst;  // nodes[node_count - 1], only its data may be written
};

struct fusion_plan {
    size_t work_size;   // shared bytes for the entire team
    size_t alignment;   // positive power of two
};

struct custom_fusion {
    uint32_t abi_version;
    size_t struct_size;
    int ggml_api_version;
    size_t tensor_size;
    size_t params_size;

    const char * name;
    const enum ggml_op * pattern;
    int pattern_size;
    uint32_t flags;

    // Metadata only: inputs may not yet have been computed. False declines
    // this match. Optional plan starts at {0, 1} and covers 1..capacity workers.
    bool (*supports)(const struct fusion_context * ctx);
    bool (*plan)(const struct fusion_context * ctx, int capacity, struct fusion_plan * plan);
    // Infallible after selection. Every worker in the actual graph team enters.
    void (*forward)(const struct ggml_compute_params * params, const struct fusion_context * ctx);
};

#if defined(_WIN32) && defined(CUSTOM_FUSION_BUILD)
__declspec(dllexport)
#elif defined(__GNUC__) && !defined(_WIN32)
__attribute__((visibility("default")))
#endif
const struct custom_fusion * custom_fusion_init(void);

#ifdef __cplusplus
}
#endif
