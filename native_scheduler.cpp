#include "loader.h"
#include "task_ranges.h"
#include "ggml-cpu.h"

#include <atomic>
#include <memory>
#include <new>

namespace {
struct cpu_context {
    int threads = 0;
    ggml_backend_t cpu = nullptr;
    ggml_context * storage = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_backend_set_n_threads_t set_threads = nullptr;
    ggml_threadpool_t pool = nullptr;
    decltype(&ggml_threadpool_free) free_pool = nullptr;

    // Only live during the synchronous graph call. The original node retains
    // its op_params, data pointers, views and strides throughout dispatch.
    custom_compute_fn compute = nullptr;
    task_info info{};
    ggml_tensor * dst = nullptr;
    std::atomic<ggml_status> status{GGML_STATUS_SUCCESS};

    ~cpu_context() {
        if (cpu)     ggml_backend_free(cpu);
        if (pool)    free_pool(pool);
        if (storage) ggml_free(storage);
    }
};

void run_shard(ggml_tensor *, int ith, int nth, void * userdata) {
    auto & ctx = *static_cast<cpu_context *>(userdata);
    const auto task = task_ranges::native(ctx.info, ith, nth);
    const auto result = ctx.compute(ctx.dst, &task);
    if (result != GGML_STATUS_SUCCESS) {
        auto expected = GGML_STATUS_SUCCESS;
        ctx.status.compare_exchange_strong(expected, result);
    }
}

void * init(int n_threads) {
    std::unique_ptr<cpu_context> ctx(new (std::nothrow) cpu_context);
    if (!ctx) return nullptr;
    ctx->threads = n_threads;
    ctx->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!ctx->cpu) return nullptr;

    const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(ctx->cpu));
    auto proc = [reg](const char * name) { return ggml_backend_reg_get_proc_address(reg, name); };
    ctx->set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(proc("ggml_backend_set_n_threads"));
    if (!ctx->set_threads) return nullptr;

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

    // Reuse a single callback node. GGML schedules it without allocating a
    // second set of tensors or traversing the original graph's dependencies.
    const size_t bytes = ggml_graph_overhead_custom(1, false) + ggml_tensor_overhead();
    ctx->storage = ggml_init({bytes, nullptr, true});
    if (!ctx->storage) return nullptr;
    ctx->graph = ggml_new_graph_custom(ctx->storage, 1, false);
    auto * task = ggml_custom_4d(ctx->storage, GGML_TYPE_F32, 1, 1, 1, 1, nullptr, 0,
                                 run_shard, GGML_N_TASKS_MAX, ctx.get());
    task->flags |= GGML_TENSOR_FLAG_COMPUTE;
    ggml_graph_add_node(ctx->graph, task);
    return ctx.release();
}

ggml_status dispatch(void * state, custom_compute_fn compute, ggml_tensor * dst, const task_info * info) {
    auto & ctx = *static_cast<cpu_context *>(state);
    ctx.compute = compute;
    ctx.info = *info;
    ctx.dst = dst;
    ctx.status.store(GGML_STATUS_SUCCESS);
    ctx.set_threads(ctx.cpu, task_ranges::worker_count(*info, ctx.threads));
    const auto status = ggml_backend_graph_compute(ctx.cpu, ctx.graph);
    ctx.dst = nullptr;
    ctx.compute = nullptr;
    return status == GGML_STATUS_SUCCESS ? ctx.status.load() : status;
}
} // namespace

const custom_scheduler native_scheduler = {
    GGML_BACKEND_API_VERSION, sizeof(ggml_tensor), init, dispatch,
    [](void * state) { delete static_cast<cpu_context *>(state); },
};
