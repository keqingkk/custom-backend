#pragma once

#include "fusion_api.h"

struct fusion_match {
    const custom_fusion * plugin = nullptr;
    fusion_context context{};
    fusion_plan plan{0, 1};

    // The matcher checks overflow before publishing this plan.
    size_t allocation_size() const {
        return plan.work_size ? plan.work_size + plan.alignment - 1 : 0;
    }
};

bool valid_fusion(const custom_fusion * api);
fusion_match match_fusion(const ggml_cgraph & graph, int start, int capacity, bool trace);
bool can_fuse_native(const ggml_cgraph & graph, int start, ggml_backend_t cpu, bool has_pool);
