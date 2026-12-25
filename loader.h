#pragma once

#include "scheduler_api.h"

bool has_operators();
bool allows_native_rms_norm_mul();
bool range_op_is_infallible(ggml_op op);
struct custom_cpu_kernel;
const custom_cpu_kernel * find_cpu_kernel(const ggml_tensor * node);
const custom_op * find_operator(const ggml_tensor * node);
const custom_scheduler * find_scheduler();
