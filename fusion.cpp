#include "fusion.h"
#include "loader.h"
#include "ggml-impl.h"

#include <cstdio>
#include <cstdint>

namespace {
// V1 handles pure tensor chains only. Do not hide arbitrary callbacks,
// state updates, explicit copies into another tensor, or metadata operations.
bool eligible_op(ggml_op op) {
    if (op <= GGML_OP_NONE || op >= GGML_OP_COUNT || ggml_op_is_empty(op)) return false;
    switch (op) {
        case GGML_OP_MAP_CUSTOM1:
        case GGML_OP_MAP_CUSTOM2:
        case GGML_OP_MAP_CUSTOM3:
        case GGML_OP_CUSTOM:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_CPY:
        case GGML_OP_SET_ROWS:
        case GGML_OP_SLEEP:
            return false;
        default:
            return true;
    }
}

// At compute time the allocator may already have reused an early input
// for the final output. Compare actual byte spans, not just tensor identity.
bool safe_input(const ggml_tensor * input, const ggml_tensor * dst, uint32_t flags) {
    if (!input->data || ggml_is_empty(input)) return false;
    const auto a = reinterpret_cast<uintptr_t>(input->data);
    const auto b = reinterpret_cast<uintptr_t>(dst->data);
    if (a == b) {
        return (flags & CUSTOM_FUSION_ALLOW_EXACT_ALIAS) &&
               input->type == dst->type && ggml_are_same_shape(input, dst) &&
               ggml_are_same_stride(input, dst);
    }
    return a < b ? b - a >= ggml_nbytes(input) : a - b >= ggml_nbytes(dst);
}

const char * rejection(const ggml_cgraph & graph, int start, int capacity, fusion_match & match) {
    const auto & ctx = match.context;
    const auto * api = match.plugin;
    if (!graph.use_counts || !graph.visited_hash_set.size) return "missing use counts";
    if (!ctx.dst->data || ggml_is_empty(ctx.dst)) return "empty output";

    for (int j = 0; j < ctx.node_count; ++j) {
        const auto * node = ctx.nodes[j];
        if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || node->view_src || ggml_is_empty(node)) {
            return "view, empty or inactive node";
        }
        if (!host_storage(node)) return "non-host storage";
        if (j + 1 < ctx.node_count && !ggml_node_has_n_uses(&graph, start + j, 1)) {
            return "shared or requested intermediate";
        }
        // The skipped nodes perform no writes. All external inputs are live
        // upon entry, and nothing else runs before the final proxy.
        bool linked = j == 0;
        for (const auto * src : node->src) {
            if (!src) continue;
            if (j && src == ctx.nodes[j - 1]) {
                linked = true;
            } else if (!safe_input(src, ctx.dst, api->flags)) {
                return "unsafe external input or output alias";
            }
        }
        if (!linked) return "not a chain";
        if (!allows_fusion(node, true, api)) return "operator veto";
    }

    if (!api->supports(&ctx)) return "unsupported input";
    if (api->plan && !api->plan(&ctx, capacity, &match.plan)) return "plan declined";
    const auto & plan = match.plan;
    if (!plan.alignment || (plan.alignment & (plan.alignment - 1)) ||
        plan.alignment > PTRDIFF_MAX || plan.work_size > PTRDIFF_MAX - (plan.alignment - 1)) {
        return "invalid workspace";
    }
    return nullptr;
}
} // namespace

bool valid_fusion(const custom_fusion * api) {
    if (!api || api->abi_version != CUSTOM_FUSION_ABI_VERSION ||
        api->struct_size < sizeof(custom_fusion) ||
        api->ggml_api_version != GGML_BACKEND_API_VERSION ||
        api->tensor_size != sizeof(ggml_tensor) || api->params_size != sizeof(ggml_compute_params) ||
        !api->name || !api->name[0] || !api->pattern ||
        api->pattern_size < 2 || api->pattern_size > CUSTOM_FUSION_MAX_NODES ||
        (api->flags & ~uint32_t(CUSTOM_FUSION_ALLOW_EXACT_ALIAS)) || !api->supports || !api->forward) {
        return false;
    }
    for (int j = 0; j < api->pattern_size; ++j) {
        if (!eligible_op(api->pattern[j])) return false;
    }
    return true;
}

fusion_match match_fusion(const ggml_cgraph & graph, int start, int capacity, bool trace) {
    auto ** nodes = graph.nodes + start;
    for (const auto * api : fusion_candidates(nodes[0]->op)) {
        const int n = api->pattern_size;
        if (n > graph.n_nodes - start) continue;
        int j = 1;
        while (j < n && nodes[j]->op == api->pattern[j]) ++j;
        if (j != n) continue;

        fusion_match match{api, {nodes, n, nodes[n - 1]}};
        const char * reason = rejection(graph, start, capacity, match);
        if (trace) {
            std::fprintf(stderr, "CustomCPU fusion [%d,%d) %s: %s\n",
                         start, start + n, api->name, reason ? reason : "selected");
        }
        if (!reason) return match;
    }
    return {};
}

// Match ggml_cpu_try_fuse_ops before bypassing any ordinary plugin.
bool can_fuse_native(const ggml_cgraph & graph, int start, ggml_backend_t cpu, bool has_pool) {
    if (!graph.use_counts || !graph.visited_hash_set.size ||
        !ggml_can_fuse(&graph, start, {GGML_OP_RMS_NORM, GGML_OP_MUL})) {
        return false;
    }
    const auto * norm = graph.nodes[start];
    const auto * mul = graph.nodes[start + 1];
    const auto * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    return norm->src[0]->type == GGML_TYPE_F32 && norm->type == GGML_TYPE_F32 &&
           mul->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
           weight->ne[0] == norm->ne[0] && weight->nb[0] == sizeof(float) &&
           ggml_backend_supports_op(cpu, norm) && ggml_backend_supports_op(cpu, mul) &&
           allows_fusion(norm, has_pool, nullptr) && allows_fusion(mul, has_pool, nullptr);
}
