#pragma once

#include "loader.h"

bool eligible_fusion_op(ggml_op op);
operator_match match_fusion(const ggml_cgraph & graph, int start, int capacity, bool trace);
bool can_fuse_native(const ggml_cgraph & graph, int start, ggml_backend_t cpu, bool has_pool);
