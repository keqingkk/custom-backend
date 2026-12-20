#pragma once

#include "scheduler_api.h"

bool has_operators();
const custom_op_v2 * find_operator(const ggml_tensor * node);
const custom_scheduler_v1 * find_scheduler();
extern const custom_scheduler_v1 native_scheduler;
