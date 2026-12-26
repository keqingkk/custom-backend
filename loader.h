#pragma once

#include "operator_api.h"
#include "threadpool_api.h"
#include <vector>

struct custom_fusion;
const std::vector<const custom_fusion *> & fusion_candidates(ggml_op first);
bool has_fusions();
bool host_storage(const ggml_tensor * node);
// A null fusion denotes the native RMS_NORM + MUL path.
bool allows_fusion(const ggml_tensor * node, bool has_pool, const custom_fusion * fusion);
bool range_op_is_infallible(ggml_op op);
struct custom_cpu_kernel;
const custom_cpu_kernel * find_cpu_kernel(const ggml_tensor * node);
const custom_op * find_operator(const ggml_tensor * node);
const custom_threadpool * find_threadpool();
struct custom_cpu_bridge;
const custom_cpu_bridge * find_cpu_bridge(ggml_backend_reg_t cpu);
