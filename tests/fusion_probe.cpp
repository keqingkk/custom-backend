#include "fusion_api.h"

#include <cstdint>
#include <cstring>

// Protocol fixture only. Write a distinctive marker so a native fallback
// cannot pass as a successful plugin callback. Never deploy outside this test.
namespace {
#ifdef TEST_FUSION_CHAIN
constexpr ggml_op pattern[] = {GGML_OP_SQR, GGML_OP_RMS_NORM, GGML_OP_MUL};
constexpr auto name = "test-chain";
#else
constexpr ggml_op pattern[] = {GGML_OP_RMS_NORM, GGML_OP_MUL};
constexpr auto name = "test-pair";
#endif
constexpr int count = sizeof(pattern) / sizeof(pattern[0]);

bool supports(const fusion_context * ctx) {
    return ctx->dst->type == GGML_TYPE_F32 && ggml_is_contiguous(ctx->dst) &&
           std::strcmp(ctx->dst->name, "decline") != 0;
}

bool plan(const fusion_context * ctx, int capacity, fusion_plan * result) {
    if (std::strcmp(ctx->dst->name, "no-plan") == 0) return false;
    result->alignment = std::strcmp(ctx->dst->name, "bad-align") == 0 ? 3 : 256;
    result->work_size = size_t(capacity) * sizeof(float);
    return true;
}

void forward(const ggml_compute_params * p, const fusion_context * ctx) {
    GGML_ASSERT(ctx->node_count == count && ctx->dst == ctx->nodes[count - 1]);
    for (int i = 0; i < count; ++i) GGML_ASSERT(ctx->nodes[i]->op == pattern[i]);
    GGML_ASSERT(p->threadpool && p->wdata && uintptr_t(p->wdata) % 256 == 0);
    GGML_ASSERT(p->wsize == 4 * sizeof(float) && p->nth <= 4);
    auto * scratch = static_cast<float *>(p->wdata);
    scratch[p->ith] = float(100 * count + p->ith);
    auto * dst = static_cast<float *>(ctx->dst->data);
    for (int64_t i = p->ith; i < ggml_nelements(ctx->dst); i += p->nth) {
        dst[i] = scratch[p->ith];
    }
}
} // namespace

extern "C" const custom_fusion * custom_fusion_init() {
    static const custom_fusion api = {
        CUSTOM_FUSION_ABI_VERSION, sizeof(custom_fusion), GGML_BACKEND_API_VERSION,
        sizeof(ggml_tensor), sizeof(ggml_compute_params), name, pattern, count, 0,
        supports, plan, forward,
    };
    return &api;
}
