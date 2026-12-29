#pragma once

#include "allocator_api.h"
#include "operator_api.h"
#include "threadpool_api.h"
#include <vector>

struct operator_match {
    const custom_operator * plugin = nullptr;
    operator_context context{};
    operator_plan plan{};

    bool fused() const { return context.node_count > 1; }
    size_t allocation_size() const {
        return plan.work_size ? plan.work_size + (plan.alignment - 1) : 0;
    }
};

// Null on success, otherwise a diagnostic explaining the pre-execution decline.
const char * plan_operator(operator_match & match, int capacity);
const custom_operator * find_operator(const ggml_tensor * node);
const std::vector<const custom_operator *> & fusion_candidates(ggml_op first);
bool has_fusions();
bool host_storage(const ggml_tensor * node);

const custom_threadpool * find_threadpool();
struct allocator_config {
    const custom_allocator * api = nullptr;
    size_t max_size = SIZE_MAX;
};
const allocator_config & find_allocator();

struct custom_cpu_bridge;
const custom_cpu_bridge * find_cpu_bridge(ggml_backend_reg_t cpu);
