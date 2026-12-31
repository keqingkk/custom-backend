#include "allocator.h"
#include "loader.h"
#include "layout.h"
#include "graph_executor.h"

#include <algorithm>
#include <cstring>
#include <new>

namespace {
constexpr char name[] = "CustomCPU";
ggml_backend_dev_t storage_device(ggml_backend_reg_t reg);

struct backend_context {
    int threads = GGML_DEFAULT_N_THREADS;
    graph_executor * executor = nullptr;
    ggml_abort_callback abort = nullptr;
    void * abort_data = nullptr;

    ~backend_context() { executor_free(executor); }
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
        executor_free(ctx.executor);
        ctx.executor = nullptr;
        ctx.threads = n;
    }
}

bool is_metadata(ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_VIEW || op == GGML_OP_RESHAPE ||
           op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

bool supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    try {
        if (is_metadata(op->op) || find_operator(op)) return true;
    } catch (const std::bad_alloc &) {
        return false;
    }
    auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    return cpu && ggml_backend_dev_supports_op(cpu, op);
}

ggml_status compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto & ctx = *static_cast<backend_context *>(backend->context);
    if (ggml_graph_n_nodes(graph) == 0) return GGML_STATUS_SUCCESS;
    if (!ctx.executor) {
        auto * storage = storage_device(backend->device->reg);
        auto * workspace = storage ? ggml_backend_dev_buffer_type(storage) : ggml_backend_cpu_buffer_type();
        ctx.executor = executor_create(ctx.threads, workspace);
    }
    if (!ctx.executor) return GGML_STATUS_FAILED;
    return executor_compute(ctx.executor, graph, ctx.abort, ctx.abort_data);
}

ggml_backend_t init_backend(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x7e, 0xf1, 0x31, 0x4c, 0x8a, 0x2a, 0x4e, 0xb0,
                              0xad, 0x94, 0x96, 0x51, 0x14, 0xeb, 0x98, 0xce };
    ggml_backend_i iface{};
    iface.get_name = [](ggml_backend_t b) { return ggml_backend_dev_name(b->device); };
    iface.free = [](ggml_backend_t b) {
        delete static_cast<backend_context *>(b->context);
        delete b;
    };
    iface.graph_compute = compute;
    if (dev == storage_device(dev->reg) || is_layout_type(ggml_backend_dev_buffer_type(dev))) {
        // The host initializes all ACCEL devices, including storage-only devices.
        iface.graph_compute = [](ggml_backend_t, ggml_cgraph * graph) {
            return ggml_graph_n_nodes(graph) == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        };
    }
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
    iface.get_description = [](ggml_backend_dev_t) { return "CPU operator and thread pool plugins"; };
    iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; };
    iface.get_memory = [](ggml_backend_dev_t, size_t * available, size_t * total) {
        *available = *total = 0;
    };
    iface.get_props = [](ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
        *props = {};
        props->name = dev->iface.get_name(dev);
        props->description = dev->iface.get_description(dev);
        props->type = dev->iface.get_type(dev);
    };
    iface.init_backend = init_backend;
    // GGML promotes CPU-pinned nodes only if the default buffer type pointers
    // are identical. A separate host-compatible type still breaks this pass.
    iface.get_buffer_type = [](ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); };
    iface.supports_op = supports_op;
    iface.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
        if (ggml_backend_buft_is_host(buft) || is_layout_type(buft)) return true;
        auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        return cpu && ggml_backend_dev_supports_buft(cpu, buft);
    };
    return iface;
}

// -ot enumerates device defaults. Publish the allocator separately so it can
// still be selected for weights without claiming any computation or taking
// precedence over CPU repacking in the model loader's operation probes.
ggml_backend_dev_t storage_device(ggml_backend_reg_t reg) {
    if (!find_allocator().api) return nullptr;
    static ggml_backend_device storage{
        [] {
            auto iface = device_interface();
            iface.get_name = [](ggml_backend_dev_t) { return "CustomCPUStorage"; };
            iface.get_description = [](ggml_backend_dev_t) { return "CustomCPU host storage (no compute)"; };
            iface.get_buffer_type = allocator_buffer_type;
            iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor *) { return false; };
            iface.supports_buft = [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t type) {
                return type == allocator_buffer_type(dev);
            };
            return iface;
        }(), reg, nullptr
    };
    return &storage;
}

ggml_backend_reg_t registration() {
    static ggml_backend_reg reg = {
        GGML_BACKEND_API_VERSION,
        {
            [](ggml_backend_reg_t) { return name; },
            [](ggml_backend_reg_t) -> size_t {
                if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) return 0;
                return 1 + size_t(find_allocator().api != nullptr) + find_layouts().size();
            },
            [](ggml_backend_reg_t r, size_t index) -> ggml_backend_dev_t {
                static ggml_backend_device device{ device_interface(), r, nullptr };
                if (index == 0) return &device;
                --index;
                if (auto * storage = storage_device(r)) {
                    if (index == 0) return storage;
                    --index;
                }
                return layout_device(r, device_interface(), index);
            },
            [](ggml_backend_reg_t, const char * proc) -> void * {
                if (std::strcmp(proc, "ggml_backend_set_n_threads") == 0) {
                    return reinterpret_cast<void *>(set_n_threads);
                }
                if (std::strcmp(proc, "ggml_backend_set_abort_callback") == 0) {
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
