#pragma once

#include "operator_api.h"
#include "threadpool_api.h"

bool allows_native_rms_norm_mul();
bool range_op_is_infallible(ggml_op op);
struct custom_cpu_kernel;
const custom_cpu_kernel * find_cpu_kernel(const ggml_tensor * node);
const custom_op * find_operator(const ggml_tensor * node);
const custom_threadpool * find_threadpool();
struct custom_cpu_bridge;
const custom_cpu_bridge * find_cpu_bridge(ggml_backend_reg_t cpu);
