#include "operator_api.h"
#include "ggml-cpu/vec.h"

#include <climits>

static bool supports_argmax(const ggml_tensor * dst) {
    const auto * src = dst->src[0];
    return src && src->type == GGML_TYPE_F32 && ggml_is_matrix(src) &&
           src->ne[0] > 0 && src->ne[0] <= INT_MAX && src->nb[0] == sizeof(float) &&
           dst->type == GGML_TYPE_I32 && ggml_is_vector(dst) &&
           dst->ne[0] == src->ne[1] && dst->nb[0] == sizeof(int32_t);
}

static task_info argmax_tasks(const ggml_tensor * dst) {
    return {dst->src[0]->ne[1], 1, 1, 1};
}

static ggml_status argmax_f32(ggml_tensor * dst, const task_context * task) {
    const ggml_tensor * src = dst->src[0];
    for (int64_t row = task->begin; row < task->end; row += task->step) {
        const auto * x = reinterpret_cast<const float *>(
            static_cast<const char *>(src->data) + row * src->nb[1]);
        int index = 0;
        // Reuse the same inline kernel as ggml_compute_forward_argmax_f32.
        ggml_vec_argmax_f32(static_cast<int>(src->ne[0]), &index, x);
        auto * result = reinterpret_cast<int32_t *>(
            static_cast<char *>(dst->data) + row * dst->nb[0]);
        *result = index;
    }
    return GGML_STATUS_SUCCESS;
}

extern "C" const custom_op * custom_op_init() {
    static const custom_op op = {
        GGML_BACKEND_API_VERSION, sizeof(ggml_tensor), GGML_OP_ARGMAX,
        supports_argmax, argmax_tasks, argmax_f32,
    };
    return &op;
}
