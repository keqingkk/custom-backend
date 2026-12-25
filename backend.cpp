#include "loader.h"
#include "native_scheduler.h"
#include "task_ranges.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <new>

namespace {
constexpr char name[] = "CustomCPU";

struct backend_context {
    int threads = GGML_DEFAULT_N_THREADS;
    const custom_scheduler * scheduler = nullptr;
    void * state = nullptr;
    native_context * native = nullptr;
    ggml_abort_callback abort = nullptr;
    void * abort_data = nullptr;

    ~backend_context() { reset(); }

    void reset() {
        native_free(native);
        native = nullptr;
        if (state) {
            scheduler->destroy(state);
            state = nullptr;
        }
    }

    bool start() {
        scheduler = find_scheduler();
        if (scheduler) {
            state = scheduler->init(threads);
            if (!state) {
                std::fprintf(stderr, "CustomCPU: scheduler init failed, using GGML CPU\n");
            }
        }
        if (!state) native = native_init(threads);
        if (!state && !native) {
            std::fprintf(stderr, "CustomCPU: cannot initialize GGML CPU scheduler\n");
            return false;
        }
        std::fprintf(stderr, "CustomCPU: scheduler=%s threads=%d\n",
                     native ? "ggml-cpu" : "plugin", threads);
        return true;
    }
};

void set_abort_callback(ggml_backend_t backend, ggml_abort_callback callback, void * data) {
    auto & ctx = *static_cast<backend_context *>(backend->context);
    ctx.abort = callback;
    ctx.abort_data = data;
}

void set_n_threads(ggml_backend_t backend, int n) {
    auto & ctx = *static_cast<backend_context *>(backend->context);
    n = std::clamp(n, 1, GGML_MAX_N_THREADS);
    if (ctx.threads != n) {
        ctx.reset();
        ctx.threads = n;
    }
}

bool is_metadata(ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_VIEW || op == GGML_OP_RESHAPE ||
           op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

bool supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    if (is_metadata(op->op) || find_operator(op)) return true;
    // External schedulers only implement the single-plugin dispatch ABI.
    if (find_scheduler()) return false;
    auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    return cpu && ggml_backend_dev_supports_op(cpu, op);
}

ggml_status compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto & ctx = *static_cast<backend_context *>(backend->context);
    if (ggml_graph_n_nodes(graph) == 0) return GGML_STATUS_SUCCESS;
    if (!ctx.native && !ctx.state && !ctx.start()) return GGML_STATUS_FAILED;
    if (ctx.native) return native_compute(ctx.native, graph, ctx.abort, ctx.abort_data);

    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || is_metadata(node->op)) {
            continue;
        }
        const auto * op = find_operator(node);
        if (!op) {
            return GGML_STATUS_FAILED;
        }
        const auto info = op->get_task_info(node);
        if (!task_ranges::valid(info)) {
            std::fprintf(stderr, "CustomCPU: invalid task description for %s\n", ggml_op_name(node->op));
            return GGML_STATUS_FAILED;
        }
        if (info.total_work == 0) continue;
        const auto status = ctx.scheduler->dispatch(ctx.state, op->compute, node, &info);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
    }
    return GGML_STATUS_SUCCESS;
}

ggml_backend_t init_backend(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x7e, 0xf1, 0x31, 0x4c, 0x8a, 0x2a, 0x4e, 0xb0,
                              0xad, 0x94, 0x96, 0x51, 0x14, 0xeb, 0x98, 0xce };
    ggml_backend_i iface{};
    iface.get_name = [](ggml_backend_t) { return name; };
    iface.free = [](ggml_backend_t b) {
        delete static_cast<backend_context *>(b->context);
        delete b;
    };
    iface.graph_compute = compute;
    auto * ctx = new (std::nothrow) backend_context;
    if (!ctx) {
        return nullptr;
    }
    auto * backend = new (std::nothrow) ggml_backend{ &guid, iface, dev, ctx };
    if (!backend) {
        delete ctx;
    }
    return backend;
}

ggml_backend_device_i device_interface() {
    ggml_backend_device_i iface{};
    iface.get_name = [](ggml_backend_dev_t) { return name; };
    iface.get_description = [](ggml_backend_dev_t) { return "CPU operator plugins"; };
    iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; };
    iface.get_memory = [](ggml_backend_dev_t, size_t * available, size_t * total) {
        *available = *total = 0;
    };
    iface.get_props = [](ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
        *props = {};
        props->name = name;
        props->description = dev->iface.get_description(dev);
        props->type = dev->iface.get_type(dev);
    };
    iface.init_backend = init_backend;
    iface.get_buffer_type = [](ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); };
    iface.supports_op = supports_op;
    iface.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
        if (ggml_backend_buft_is_host(buft)) return true;
        if (find_scheduler()) return false;
        auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        return cpu && ggml_backend_dev_supports_buft(cpu, buft);
    };
    return iface;
}

ggml_backend_reg_t registration() {
    static ggml_backend_reg reg = {
        GGML_BACKEND_API_VERSION,
        {
            [](ggml_backend_reg_t) { return name; },
            [](ggml_backend_reg_t) -> size_t {
                return (has_operators() || ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) ? 1 : 0;
            },
            [](ggml_backend_reg_t r, size_t index) -> ggml_backend_dev_t {
                static ggml_backend_device device{ device_interface(), r, nullptr };
                return index == 0 ? &device : nullptr;
            },
            [](ggml_backend_reg_t, const char * proc) -> void * {
                if (std::strcmp(proc, "ggml_backend_set_n_threads") == 0) {
                    return reinterpret_cast<void *>(set_n_threads);
                }
                if (std::strcmp(proc, "ggml_backend_set_abort_callback") == 0 && !find_scheduler()) {
                    return reinterpret_cast<void *>(set_abort_callback);
                }
                return nullptr;
            },
        },
        nullptr,
    };
    return &reg;
}
} // namespace

GGML_BACKEND_DL_IMPL(registration)
