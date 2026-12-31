#include "operator_api.h"
#include "layouts/interleave.h"

#include <cmath>
#include <cstring>

// RMS_NORM + MUL example: contiguous F32 matrices with a per-column scale vector.
static bool supports(const operator_context * ctx) {
    const auto * norm = ctx->nodes[0];
    const auto * x = norm->src[0];
    const auto * w = ctx->dst->src[1];
    if (ctx->layouts && (!w || custom_operator_layout(ctx, x) ||
        !interleave::compatible(custom_operator_layout(ctx, w), w))) return false;
    return ctx->dst->src[0] == norm && x && w &&
           x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
           norm->type == GGML_TYPE_F32 && ctx->dst->type == GGML_TYPE_F32 &&
           ggml_is_matrix(x) && ggml_is_vector(w) && w->ne[0] == x->ne[0] &&
           ggml_are_same_shape(x, ctx->dst) && ggml_is_contiguous(x) &&
           ggml_is_contiguous(w) && ggml_is_contiguous(ctx->dst);
}

static void compute(const ggml_compute_params * p, const operator_context * ctx) {
    const auto * norm = ctx->nodes[0];
    const auto * x = static_cast<const float *>(norm->src[0]->data);
    const auto * view = custom_operator_layout(ctx, ctx->dst->src[1]);
    const auto * w = static_cast<const float *>(view ? view->data : ctx->dst->src[1]->data);
    auto * y = static_cast<float *>(ctx->dst->data);
    const int64_t width = ctx->dst->ne[0];
    float eps;
    std::memcpy(&eps, norm->op_params, sizeof(eps));
    for (int64_t row = p->ith; row < ctx->dst->ne[1]; row += p->nth) {
        const int64_t off = row * width;
        double sum = 0;
        for (int64_t j = 0; j < width; ++j) sum += x[off+j] * x[off+j];
        const float scale = 1.f / std::sqrt(float(sum / width) + eps);
        if (view) {
            for (int64_t j = 0; j < width; ++j) y[off+j] = x[off+j] * scale * w[interleave::column(j, width)];
        } else {
            for (int64_t j = 0; j < width; ++j) y[off+j] = x[off+j] * scale * w[j];
        }
    }
}

extern "C" const custom_operator * custom_operator_init() {
    static const ggml_op pattern[] = {GGML_OP_RMS_NORM, GGML_OP_MUL};
    static const custom_operator api = {
        CUSTOM_OPERATOR_ABI_VERSION, sizeof(custom_operator), GGML_BACKEND_API_VERSION,
        sizeof(ggml_tensor), sizeof(ggml_compute_params), "norm_mul",
        pattern, 2, CUSTOM_OP_INFALLIBLE | CUSTOM_OP_SUPPORT_LAYOUT, supports, nullptr, compute, nullptr
    };
    return &api;
}
