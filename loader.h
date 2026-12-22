#pragma once

#include "scheduler_api.h"

bool has_operators();
const custom_op * find_operator(const ggml_tensor * node);
const custom_scheduler * find_scheduler();
extern const custom_scheduler native_scheduler;
