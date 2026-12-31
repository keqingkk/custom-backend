#include "operator_api.h"
#include "layouts/interleave.h"

// Only claim MUL with an interleaved scale vector. Other inputs stay native.
static bool supports(const operator_context * ctx) {
    const auto * dst = ctx->dst;
    const auto * x = dst->src[0];
    const auto * w = dst->src[1];
    return x && w && !custom_operator_layout(ctx, x) &&
           interleave::compatible(custom_operator_layout(ctx, w), w) &&
           ggml_is_vector(w) && w->ne[0] == x->ne[0] &&
           x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           ggml_are_same_shape(x, dst) && ggml_is_contiguous(x) && ggml_is_contiguous(dst);
}

static void compute(const ggml_compute_params * p, const operator_context * ctx) {
    const auto * dst = ctx->dst;
    const auto * x = static_cast<const float *>(dst->src[0]->data);
    const auto * w = static_cast<const float *>(custom_operator_layout(ctx, dst->src[1])->data);
    auto * y = static_cast<float *>(dst->data);
    const int64_t width = dst->ne[0];
    const int64_t rows = ggml_nrows(dst);
    for (int64_t row = p->ith; row < rows; row += p->nth) {
        for (int64_t j = 0; j < width; ++j) {
            const auto i = row * width + j;
            y[i] = x[i] * w[interleave::column(j, width)];
        }
    }
}

extern "C" const custom_operator * custom_operator_init() {
    static const ggml_op pattern[] = {GGML_OP_MUL};
    static const custom_operator api = {
        CUSTOM_OPERATOR_ABI_VERSION, sizeof(custom_operator), GGML_BACKEND_API_VERSION,
        sizeof(ggml_tensor), sizeof(ggml_compute_params), "interleave_mul", pattern, 1,
        CUSTOM_OP_INFALLIBLE | CUSTOM_OP_SUPPORT_LAYOUT | CUSTOM_OP_ALLOW_CUSTOM_FUSION,
        supports, nullptr, compute, nullptr
    };
    return &api;
}
