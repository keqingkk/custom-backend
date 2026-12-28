#include "operator_api.h"
#include "task_ranges.h"
#include "ggml-cpu/vec.h"

#include <climits>
#include <cmath>
#include <cstring>
#include <type_traits>

static float epsilon(const ggml_tensor * dst) {
    float eps;
    std::memcpy(&eps, dst->op_params, sizeof(eps));
    return eps;
}

static bool supports_rms_norm(const operator_context * ctx) {
    const auto * dst = ctx->dst;
    const auto * src = dst->src[0];
    if (!src || src->type != dst->type ||
        (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_BF16)) {
        return false;
    }
    const size_t element_size = ggml_type_size(src->type);
    return ggml_are_same_shape(src, dst) && !ggml_is_empty(src) && src->ne[0] <= INT_MAX &&
           src->nb[0] == element_size && dst->nb[0] == element_size && epsilon(dst) >= 0.0f;
}

static float to_f32(float value)       { return value; }
static float to_f32(ggml_bf16_t value) { return GGML_BF16_TO_FP32(value); }

template <typename T>
static void normalize_row(const T * x, T * y, int n, float eps) {
    ggml_float sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const float v = to_f32(x[i]);
        sum += static_cast<ggml_float>(v * v);
    }
    const float mean = static_cast<float>(sum / n);
    const float scale = 1.0f / std::sqrt(mean + eps);

    if constexpr (std::is_same_v<T, float>) {
        if (x != y) {
            std::memcpy(y, x, n * sizeof(float));
        }
        ggml_vec_scale_f32(n, y, scale);
    } else {
        for (int i = 0; i < n; ++i) {
            y[i] = GGML_FP32_TO_BF16(to_f32(x[i]) * scale);
        }
    }
}

static task_ranges::task_info rms_norm_tasks(const ggml_tensor * dst) {
    // A work unit covers the same row index in every outer slice.
    return {dst->ne[1], 1, 1, GGML_MAX_N_THREADS};
}

template <typename T>
static void rms_norm_rows(ggml_tensor * dst, float eps, const task_ranges::task_context & task) {
    const auto * src = dst->src[0];
    const int n = static_cast<int>(src->ne[0]);
    for (int64_t i3 = 0; i3 < src->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < src->ne[2]; ++i2) {
            for (int64_t i1 = task.begin; i1 < task.end; i1 += task.step) {
                const auto * x = static_cast<const char *>(src->data) +
                    i1 * src->nb[1] + i2 * src->nb[2] + i3 * src->nb[3];
                auto * y = static_cast<char *>(dst->data) +
                    i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3];
                normalize_row(reinterpret_cast<const T *>(x), reinterpret_cast<T *>(y), n, eps);
            }
        }
    }
}

static bool plan_rms_norm(const operator_context * ctx, int capacity, operator_plan * plan) {
    plan->n_tasks = task_ranges::worker_count(rms_norm_tasks(ctx->dst), capacity);
    return true;
}

static void compute_rms_norm(const ggml_compute_params * params, const operator_context * ctx) {
    auto * dst = ctx->dst;
    const auto task = task_ranges::partition(rms_norm_tasks(dst), params->ith, params->nth);
    if (task.begin == task.end) return;
    const auto run = dst->type == GGML_TYPE_F32 ? rms_norm_rows<float> : rms_norm_rows<ggml_bf16_t>;
    run(dst, epsilon(dst), task);
}

extern "C" const custom_operator * custom_operator_init() {
    static const ggml_op pattern[] = {GGML_OP_RMS_NORM};
    static const custom_operator op = {
        CUSTOM_OPERATOR_ABI_VERSION, sizeof(custom_operator), GGML_BACKEND_API_VERSION,
        sizeof(ggml_tensor), sizeof(ggml_compute_params), "rms_norm", pattern, 1,
        CUSTOM_OP_INFALLIBLE | CUSTOM_OP_NATIVE_RMS_NORM_MUL | CUSTOM_OP_ALLOW_CUSTOM_FUSION,
        supports_rms_norm, plan_rms_norm, compute_rms_norm, nullptr
    };
    return &op;
}
