#include "operator_api.h"

#include <chrono>
#include <cstring>
#include <thread>

// Decline ordinary SQR nodes. The named node reports a late worker error.
extern "C" const custom_operator * custom_operator_init() {
    static const ggml_op pattern[] = {GGML_OP_SQR};
    static const custom_operator op = {
        CUSTOM_OPERATOR_ABI_VERSION, sizeof(custom_operator), GGML_BACKEND_API_VERSION,
        sizeof(ggml_tensor), sizeof(ggml_compute_params), "failing_sqr", pattern, 1, 0,
        [](const operator_context * ctx) {
            GGML_ASSERT(ctx->node_count == 1 && ctx->nodes[0] == ctx->dst && !ctx->status);
            return std::strcmp(ctx->dst->name, "fail") == 0;
        },
        [](const operator_context * ctx, int capacity, operator_plan * plan) {
            GGML_ASSERT(!ctx->status && plan->n_tasks == capacity);
            plan->work_size = size_t(capacity);
            plan->alignment = 128;
            return true;
        },
        [](const ggml_compute_params * params, const operator_context * ctx) {
            GGML_ASSERT(ctx->status && *ctx->status == GGML_STATUS_SUCCESS);
            GGML_ASSERT(params->threadpool && params->wsize >= size_t(params->nth));
            GGML_ASSERT(params->wdata && uintptr_t(params->wdata) % 128 == 0);
            if (params->ith != params->nth - 1) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            *ctx->status = GGML_STATUS_FAILED;
        },
        nullptr,
    };
    return &op;
}
