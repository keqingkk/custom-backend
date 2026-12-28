#include "operator_api.h"
#include "ggml-cpu/vec.h"

#include <climits>

static bool supports_argmax(const operator_context * ctx) {
    const auto * dst = ctx->dst;
    const auto * src = dst->src[0];
    return src && src->type == GGML_TYPE_F32 && ggml_is_matrix(src) &&
           src->ne[0] > 0 && src->ne[0] <= INT_MAX && src->nb[0] == sizeof(float) &&
           dst->type == GGML_TYPE_I32 && ggml_is_vector(dst) &&
           dst->ne[0] == src->ne[1] && dst->nb[0] == sizeof(int32_t);
}

static bool plan_argmax(const operator_context *, int, operator_plan * plan) {
    plan->n_tasks = 1;
    return true;
}

static void argmax_f32(const ggml_compute_params * params, const operator_context * ctx) {
    // A different node can request a larger team for this graph.
    if (params->ith != 0) return;
    auto * dst = ctx->dst;
    const ggml_tensor * src = dst->src[0];
    for (int64_t row = 0; row < src->ne[1]; ++row) {
        const auto * x = reinterpret_cast<const float *>(
            static_cast<const char *>(src->data) + row * src->nb[1]);
        int index = 0;
        // Reuse the same inline kernel as ggml_compute_forward_argmax_f32.
        ggml_vec_argmax_f32(static_cast<int>(src->ne[0]), &index, x);
        auto * result = reinterpret_cast<int32_t *>(
            static_cast<char *>(dst->data) + row * dst->nb[0]);
        *result = index;
    }
}

extern "C" const custom_operator * custom_operator_init() {
    static const ggml_op pattern[] = {GGML_OP_ARGMAX};
    static const custom_operator op = {
        CUSTOM_OPERATOR_ABI_VERSION, sizeof(custom_operator), GGML_BACKEND_API_VERSION,
        sizeof(ggml_tensor), sizeof(ggml_compute_params), "argmax", pattern, 1,
        CUSTOM_OP_INFALLIBLE, supports_argmax, plan_argmax, argmax_f32, nullptr
    };
    return &op;
}
