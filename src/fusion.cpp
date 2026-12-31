#include "fusion.h"
#include "layout.h"
#include "ggml-impl.h"

#include <cstdio>
#include <cstdint>

// Fusion handles pure tensor chains only. Do not hide arbitrary callbacks,
// state updates, explicit copies into another tensor, or metadata operations.
bool eligible_fusion_op(ggml_op op) {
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

namespace {
// Only the single-node implementation that would handle this input may veto.
// A null candidate denotes the native RMS_NORM + MUL implementation.
bool allows_fusion(const ggml_tensor * node, const custom_operator * candidate) {
    const auto * op = find_operator(node);
    if (!op) return true;
    if (!candidate) return (op->flags & CUSTOM_OP_NATIVE_RMS_NORM_MUL) != 0;
    return op->allow_fusion ? op->allow_fusion(candidate) : (op->flags & CUSTOM_OP_ALLOW_CUSTOM_FUSION) != 0;
}

// At compute time the allocator may already have reused an early input
// for the final output. Compare actual byte spans, not just tensor identity.
bool safe_input(const ggml_tensor * input, const ggml_tensor * dst, uint32_t flags) {
    if (!input->data || ggml_is_empty(input)) return false;
    const auto a = reinterpret_cast<uintptr_t>(input->data);
    const auto b = reinterpret_cast<uintptr_t>(dst->data);
    if (a == b) {
        return (flags & CUSTOM_OP_ALLOW_EXACT_ALIAS) &&
               input->type == dst->type && ggml_are_same_shape(input, dst) &&
               ggml_are_same_stride(input, dst);
    }
    return a < b ? b - a >= ggml_nbytes(input) : a - b >= ggml_nbytes(dst);
}

const char * rejection(const ggml_cgraph & graph, int start, int capacity, operator_match & match) {
    const auto & ctx = match.context;
    const auto * api = match.plugin;
    if (!graph.use_counts || !graph.visited_hash_set.size) return "missing use counts";
    if (!ctx.dst->data || ggml_is_empty(ctx.dst)) return "empty output";
    if (!bind_inputs(match)) return "unsupported storage or layout alias";

    for (int j = 0; j < ctx.node_count; ++j) {
        const auto * node = ctx.nodes[j];
        if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || node->view_src || ggml_is_empty(node)) {
            return "view, empty or inactive node";
        }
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
        if (!allows_fusion(node, api)) return "operator veto";
    }

    if (!api->supports(&ctx)) return "unsupported input";
    return plan_operator(match, capacity);
}
} // namespace

operator_match match_fusion(const ggml_cgraph & graph, int start, int capacity, bool trace) {
    auto ** nodes = graph.nodes + start;
    for (const auto * api : fusion_candidates(nodes[0]->op)) {
        const int n = api->pattern_size;
        if (n > graph.n_nodes - start) continue;
        int j = 1;
        while (j < n && nodes[j]->op == api->pattern[j]) ++j;
        if (j != n) continue;

        operator_match match{api, {nodes, n, nodes[n - 1], nullptr, nullptr}, {}, {}};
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
    if (!find_layouts().empty() && (layout_inputs(norm) || layout_inputs(mul) ||
                                    layout_tensor(norm) || layout_tensor(mul))) return false;
    const auto * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    return norm->src[0]->type == GGML_TYPE_F32 && norm->type == GGML_TYPE_F32 &&
           mul->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
           weight->ne[0] == norm->ne[0] && weight->nb[0] == sizeof(float) &&
           ggml_backend_supports_op(cpu, norm) && ggml_backend_supports_op(cpu, mul) &&
           (!has_pool || (allows_fusion(norm, nullptr) && allows_fusion(mul, nullptr)));
}
