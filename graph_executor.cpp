#include "graph_executor.h"
#include "allocator.h"
#include "bridge/cpu_bridge.h"
#include "fusion.h"
#include "loader.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <thread>
#include <vector>

struct graph_executor {
    struct job {
        int index;
        graph_executor * owner;
        operator_match match;
        ggml_tensor proxy;
        void * work_data = nullptr;
        int callback_team = 0;
    };

    int threads = 0;
    bool native_rms_norm_mul = false;
    bool custom_fusions = false;
    bool trace_fusions = false;
    ggml_backend_t cpu = nullptr;
    const custom_threadpool * plugin = nullptr;
    void * workers = nullptr;
    const custom_cpu_bridge * bridge = nullptr;
    ggml_threadpool_t pool = nullptr;
    decltype(&ggml_threadpool_free) free_pool = nullptr;

    std::vector<ggml_tensor *> nodes;
    ggml_tensor skipped{}; // read-only GGML_OP_NONE in the private node array
    ggml_backend_buffer_type_t workspace_type = nullptr;
    ggml_backend_buffer_t scratch = nullptr;
    std::vector<job> jobs;
    ggml_abort_callback abort = nullptr;
    void * abort_data = nullptr;
    std::atomic<ggml_status> status{GGML_STATUS_SUCCESS};
    std::atomic<int> finished{0};

    ~graph_executor() {
        if (workers) plugin->destroy(workers);
        if (scratch) ggml_backend_buffer_free(scratch);
        if (bridge && pool) bridge->destroy(pool);
        if (cpu) ggml_backend_free(cpu);
        if (pool && !bridge) free_pool(pool);
    }
};

namespace {
bool should_abort(void * userdata) {
    auto & ctx = *static_cast<graph_executor *>(userdata);
    return ctx.status.load() != GGML_STATUS_SUCCESS || (ctx.abort && ctx.abort(ctx.abort_data));
}

void run_operator(ggml_tensor *, int ith, int nth, void * userdata) {
    auto & job = *static_cast<graph_executor::job *>(userdata);
    auto & ctx = *job.owner;
    const auto & match = job.match;
    const ggml_compute_params params{ith, nth, match.plan.work_size, job.work_data, ctx.pool, false};
    const bool fallible = !(match.plugin->flags & CUSTOM_OP_INFALLIBLE);
    ggml_status result = GGML_STATUS_SUCCESS;
    auto call = match.context;
    if (fallible) call.status = &result;
    match.plugin->forward(&params, &call);
    if (ith == 0) job.callback_team = nth;
    if (result != GGML_STATUS_SUCCESS) {
        auto expected = GGML_STATUS_SUCCESS;
        ctx.status.compare_exchange_strong(expected, result);
    }

    // GGML checks for abort on worker 0 BEFORE its inter-node barrier.
    // Wait for every worker, including workers with no local work. A planning
    // hint cannot reduce the actual number of participants in a graph barrier.
    if (fallible && nth > 1) {
        if (ith != 0) {
            ctx.finished.fetch_add(1);
        } else {
            while (ctx.finished.load() != nth - 1) std::this_thread::yield();
            ctx.finished.store(0);
        }
    }
}

ggml_status prepare(graph_executor & ctx, ggml_cgraph & graph) {
    size_t required = 0;
    for (int i = 0; i < graph.n_nodes; ++i) {
        auto * node = graph.nodes[i];
        if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_op_is_empty(node->op)) continue;

        operator_match match;
        if (ctx.custom_fusions) {
            match = match_fusion(graph, i, ctx.threads, ctx.trace_fusions);
        }
        if (!match.plugin && ctx.native_rms_norm_mul && node->op == GGML_OP_RMS_NORM &&
            can_fuse_native(graph, i, ctx.cpu, ctx.pool != nullptr)) {
            if (ctx.trace_fusions) std::fprintf(stderr, "CustomCPU fusion [%d,%d) native RMS_NORM + MUL\n", i, i + 2);
            ++i;
            continue;
        }
        if (!match.plugin && ctx.pool) {
            if (const auto * api = find_operator(node)) {
                match = {api, {graph.nodes + i, 1, node, nullptr}};
                if (const char * reason = plan_operator(match, ctx.threads)) {
                    std::fprintf(stderr, "CustomCPU: %s at %d: %s, trying GGML CPU\n", api->name, i, reason);
                    match = {};
                }
            }
        }
        if (!match.plugin) {
            if (!ggml_backend_supports_op(ctx.cpu, node)) return GGML_STATUS_FAILED;
            continue;
        }

        i += match.context.node_count - 1;
        ctx.jobs.push_back({i, &ctx, match, *match.context.dst});
        required = std::max(required, match.allocation_size());
    }
    if (ctx.jobs.empty()) return GGML_STATUS_SUCCESS;

    // The team joins at node boundaries. Share storage, but expose only the
    // size of the current plan, even after a larger graph or another fusion.
    if (required && (!ctx.scratch || ggml_backend_buffer_get_size(ctx.scratch) < required)) {
        auto buffer = allocate_workspace(ctx.workspace_type, required);
        if (!buffer) return GGML_STATUS_ALLOC_FAILED;
        if (ctx.scratch) ggml_backend_buffer_free(ctx.scratch);
        ctx.scratch = buffer;
    }

    // Only replace entries in a private node array. Downstream src pointers,
    // original op_params, storage, views and GGML's use counts remain intact.
    ctx.nodes.assign(graph.nodes, graph.nodes + graph.n_nodes);
    graph.nodes = ctx.nodes.data();
    graph.uid = 0;
    // No more vector growth once userdata addresses are published.
    for (auto & job : ctx.jobs) {
        graph.nodes[job.index] = &job.proxy;
        const auto & match = job.match;
        if (match.fused()) {
            const int first = job.index + 1 - match.context.node_count;
            std::fill(graph.nodes + first, graph.nodes + job.index, &ctx.skipped);
        }
        if (match.plan.work_size) {
            size_t space = ggml_backend_buffer_get_size(ctx.scratch);
            void * base = ggml_backend_buffer_get_base(ctx.scratch);
            job.work_data = std::align(match.plan.alignment, match.plan.work_size, base, space);
            if (!job.work_data) return GGML_STATUS_ALLOC_FAILED;
        }
        job.proxy.op = GGML_OP_CUSTOM;
        const ggml_custom_op_params params{run_operator, match.plan.n_tasks, &job};
        ggml_set_op_params(&job.proxy, &params, sizeof(params));
    }
    return GGML_STATUS_SUCCESS;
}
} // namespace

graph_executor * executor_create(int n_threads, ggml_backend_buffer_type_t workspace_type) {
    std::unique_ptr<graph_executor> ctx(new (std::nothrow) graph_executor);
    if (!ctx) return nullptr;
    ctx->threads = n_threads;
    ctx->workspace_type = workspace_type;
    ctx->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!ctx->cpu) return nullptr;
    const char * disable = std::getenv("GGML_CPU_DISABLE_FUSION");
    ctx->native_rms_norm_mul = !disable || std::atoi(disable) != 1;
    const char * disable_custom = std::getenv("CUSTOM_CPU_DISABLE_FUSION");
    ctx->custom_fusions = has_fusions() && (!disable_custom || std::atoi(disable_custom) != 1);
    const char * trace = std::getenv("CUSTOM_CPU_FUSION_TRACE");
    ctx->trace_fusions = trace && std::atoi(trace) == 1;

    const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(ctx->cpu));
    auto proc = [reg](const char * name) { return ggml_backend_reg_get_proc_address(reg, name); };
    const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(proc("ggml_backend_set_n_threads"));
    const auto set_abort = reinterpret_cast<ggml_backend_set_abort_callback_t>(proc("ggml_backend_set_abort_callback"));
    if (!set_threads || !set_abort) return nullptr;
    set_threads(ctx->cpu, n_threads);
    set_abort(ctx->cpu, should_abort, ctx.get());

    ctx->plugin = find_threadpool();
    if (ctx->plugin) {
        ctx->bridge = find_cpu_bridge(reg);
        if (!ctx->bridge) {
            std::fprintf(stderr, "CustomCPU: thread pool plugin requires a compatible ggml-cpu "
                                 "bridge built with GGML_OPENMP=OFF\n");
            return nullptr;
        }
        ctx->pool = ctx->bridge->create(n_threads);
        if (!ctx->pool) return nullptr;
        ctx->workers = ctx->plugin->create(n_threads);
        if (!ctx->workers) {
            std::fprintf(stderr, "CustomCPU: thread pool plugin creation failed\n");
            return nullptr;
        }
        std::fprintf(stderr, "CustomCPU: threadpool=plugin capacity=%d\n", n_threads);
        return ctx.release();
    }

    // CPU is dynamically loaded. Use its registry instead of linking ggml-cpu.
    const auto create = reinterpret_cast<decltype(&ggml_threadpool_new)>(proc("ggml_threadpool_new"));
    const auto attach = reinterpret_cast<decltype(&ggml_backend_cpu_set_threadpool)>(proc("ggml_backend_cpu_set_threadpool"));
    ctx->free_pool = reinterpret_cast<decltype(&ggml_threadpool_free)>(proc("ggml_threadpool_free"));
    if (create && attach && ctx->free_pool) {
        auto params = ggml_threadpool_params_default(n_threads);
        params.poll = 0; // park idle workers while the host CPU backend runs
        ctx->pool = create(&params);
        if (!ctx->pool) return nullptr;
        attach(ctx->cpu, ctx->pool);
    }

    if (!ctx->pool) {
        std::fprintf(stderr, "CustomCPU: no GGML pool handle, skipping operator plugins\n");
        ctx->custom_fusions = false;
    }
    std::fprintf(stderr, "CustomCPU: threadpool=ggml-cpu capacity=%d\n", n_threads);
    return ctx.release();
}

void executor_free(graph_executor * ctx) {
    delete ctx;
}

ggml_status executor_compute(graph_executor * ctx, ggml_cgraph * graph,
                           ggml_abort_callback abort, void * abort_data) {
    ggml_cgraph mixed = *graph;
    ctx->status.store(GGML_STATUS_SUCCESS);
    ctx->abort = abort;
    ctx->abort_data = abort_data;
    ggml_status status;
    try {
        status = prepare(*ctx, mixed);
        if (status == GGML_STATUS_SUCCESS) {
            if (ctx->bridge) {
                status = ctx->bridge->compute(ctx->pool, &mixed, should_abort, ctx,
                                              ctx->plugin->run_team, ctx->workers);
            } else {
                status = ggml_backend_graph_compute(ctx->cpu, &mixed);
            }
        }
    } catch (const std::bad_alloc &) {
        status = GGML_STATUS_ALLOC_FAILED;
    }
    if (ctx->trace_fusions) {
        for (const auto & job : ctx->jobs) {
            if (job.match.fused() && job.callback_team) {
                std::fprintf(stderr, "CustomCPU fusion %s at %d executed team=%d\n",
                             job.match.plugin->name, job.index, job.callback_team);
            }
        }
    }
#ifdef CUSTOM_CPU_TESTING
    // Read worker zero's observations only after the whole team has joined.
    // A loaded DLL or a prepared proxy alone does not prove execution.
    if (std::getenv("CUSTOM_CPU_TEST_TRACE") && status == GGML_STATUS_SUCCESS) {
        int nodes = 0, singles = 0, fusions = 0;
        for (int i = 0; i < graph->n_nodes; ++i) {
            const auto * t = graph->nodes[i];
            if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) && !ggml_op_is_empty(t->op)) ++nodes;
        }
        std::fprintf(stderr, "CustomCPU trace pool=%s nodes=%d", ctx->bridge ? "plugin" : "ggml", nodes);
        for (const auto & job : ctx->jobs) {
            if (!job.callback_team) continue;
            if (job.match.fused()) ++fusions;
            else ++singles;
            std::fprintf(stderr, " %d:%s:%s:%d", job.index, job.match.fused() ? "fusion" : "operator",
                         job.match.fused() ? job.match.plugin->name : ggml_op_name(job.match.context.dst->op),
                         job.callback_team);
        }
        std::fprintf(stderr, " operators=%d fusions=%d\n", singles, fusions);
    }
#endif
    ctx->nodes.clear();
    ctx->jobs.clear();
    const auto plugin_status = ctx->status.load();
    return plugin_status != GGML_STATUS_SUCCESS ? plugin_status : status;
}
