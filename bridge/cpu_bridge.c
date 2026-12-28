// Compiled IN PLACE OF ggml-cpu.c inside ggml-cpu. This keeps the static
// worker entry, barriers, packed-buffer kernels and plugins in one CPU module.
#include "ggml-cpu/ggml-cpu.c"
#include "cpu_bridge.h"

#ifdef GGML_USE_OPENMP
#error "External workers require the non-OpenMP GGML barrier. Configure GGML_OPENMP=OFF."
#endif

struct custom_team_state {
    struct ggml_threadpool tp; // first member, shared with GGML kernels
    uint8_t * workspace;
    size_t workspace_size;
    bool ran;
};

static ggml_threadpool_t team_create(int capacity) {
    if (capacity < 1 || capacity > GGML_MAX_N_THREADS) return NULL;
    struct custom_team_state * state = ggml_aligned_malloc(sizeof(*state));
    if (!state) return NULL;
    memset(state, 0, sizeof(*state));

    // No GGML worker threads, kickoff, mutex or condition variable. The plugin
    // publishes work and joins the team. Only the graph execution fields are used.
    struct ggml_threadpool * tp = &state->tp;
    tp->n_threads = capacity;
    tp->workers = calloc((size_t) capacity, sizeof(*tp->workers));
    if (!tp->workers) {
        ggml_aligned_free(state, sizeof(*state));
        return NULL;
    }
    for (int i = 0; i < capacity; ++i) {
        tp->workers[i].ith = i;
        tp->workers[i].threadpool = tp;
    }
    return tp;
}

static void team_destroy(ggml_threadpool_t tp) {
    struct custom_team_state * state = (struct custom_team_state *) tp;
    if (state->workspace) ggml_aligned_free(state->workspace, state->workspace_size);
    free(tp->workers);
    ggml_aligned_free(state, sizeof(*state));
}

static void team_worker(void * data, int ith) {
    struct custom_team_state * state = data;
    struct ggml_threadpool * tp = &state->tp;
    GGML_ASSERT(ith >= 0 && ith < tp->cplan->n_threads);
    if (ith == 0) state->ran = true;
    // GGML may bind each worker on entry. Do not leave the caller or a
    // persistent plugin thread with a different mask after a NUMA graph.
#if defined(__gnu_linux__)
    cpu_set_t previous;
    const bool restore = ggml_is_numa() &&
        pthread_getaffinity_np(pthread_self(), sizeof(previous), &previous) == 0;
#endif
    ggml_graph_compute_thread(&tp->workers[ith]);
#if defined(__gnu_linux__)
    if (restore) pthread_setaffinity_np(pthread_self(), sizeof(previous), &previous);
#endif
}

static enum ggml_status team_compute(ggml_threadpool_t tp, struct ggml_cgraph * graph,
                                     ggml_abort_callback abort_cb, void * abort_data,
                                     custom_run_team run_team, void * pool) {
    struct custom_team_state * state = (struct custom_team_state *) tp;
    struct ggml_cplan plan = ggml_graph_plan(graph, tp->n_threads, tp);
    if (plan.n_threads < 1 || plan.n_threads > tp->n_threads) return GGML_STATUS_FAILED;

    if (plan.work_size > state->workspace_size) {
        uint8_t * buffer = ggml_aligned_malloc(plan.work_size);
        if (!buffer) return GGML_STATUS_ALLOC_FAILED;
        if (state->workspace) ggml_aligned_free(state->workspace, state->workspace_size);
        state->workspace = buffer;
        state->workspace_size = plan.work_size;
    }
    plan.work_data = plan.work_size ? state->workspace : NULL;
    plan.abort_callback = abort_cb;
    plan.abort_callback_data = abort_data;

    // Mirror ggml_graph_compute before kickoff. Nobody polls n_graph here,
    // so only the active-count field is needed, including on one-worker graphs.
    tp->cgraph = graph;
    tp->cplan = &plan;
    tp->current_chunk = 0;
    tp->abort = -1;
    tp->ec = GGML_STATUS_SUCCESS;
    tp->n_barrier = 0;
    tp->n_barrier_passed = 0;
    tp->n_graph = plan.n_threads;
    state->ran = false;
    const bool ok = run_team(pool, plan.n_threads, team_worker, state);
    tp->cgraph = NULL;
    tp->cplan = NULL;
    return ok && state->ran ? tp->ec : GGML_STATUS_FAILED;
}

GGML_BACKEND_API const struct custom_cpu_bridge * custom_cpu_bridge_init(
    uint32_t bridge_abi, int backend_api, size_t tensor_size, size_t graph_size, size_t params_size);

const struct custom_cpu_bridge * custom_cpu_bridge_init(
        uint32_t bridge_abi, int backend_api, size_t tensor_size, size_t graph_size, size_t params_size) {
    static const struct custom_cpu_bridge api = { team_create, team_destroy, team_compute };
    if (bridge_abi != CUSTOM_BRIDGE_ABI_VERSION || backend_api != GGML_BACKEND_API_VERSION ||
        tensor_size != sizeof(struct ggml_tensor) ||
        graph_size != sizeof(struct ggml_cgraph) || params_size != sizeof(struct ggml_compute_params)) {
        return NULL;
    }
    return &api;
}
