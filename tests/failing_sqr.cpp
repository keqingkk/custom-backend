#include "operator_api.h"

#include <chrono>
#include <cstring>
#include <thread>

// Decline ordinary SQR nodes. The named node reports a late worker error.
extern "C" const custom_op * custom_op_init() {
    static const custom_op op = {
        GGML_BACKEND_API_VERSION, sizeof(ggml_tensor), GGML_OP_SQR,
        [](const ggml_tensor * t) { return std::strcmp(t->name, "fail") == 0; },
        [](const ggml_tensor *) { return task_info{2, 1, 1, 2}; },
        [](ggml_tensor *, const task_context * t) {
            if (t->worker_id != t->num_workers - 1) return GGML_STATUS_SUCCESS;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            return GGML_STATUS_FAILED;
        },
    };
    return &op;
}
