#include "operator_api.h"

#include <new>

bool has_operators();
const custom_op_v1 * find_operator(const ggml_tensor * node);

namespace {
constexpr char name[] = "CustomCPU";

bool is_metadata(ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_VIEW || op == GGML_OP_RESHAPE ||
           op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

bool supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    return is_metadata(op->op) || find_operator(op) != nullptr;
}

ggml_status compute(ggml_backend_t, ggml_cgraph * graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || is_metadata(node->op)) {
            continue;
        }
        const auto * op = find_operator(node);
        if (!op) {
            return GGML_STATUS_FAILED;
        }
        const auto status = op->compute(node);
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
    iface.free = [](ggml_backend_t b) { delete b; };
    iface.graph_compute = compute;
    return new (std::nothrow) ggml_backend{ &guid, iface, dev, nullptr };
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
        return ggml_backend_buft_is_host(buft);
    };
    return iface;
}

ggml_backend_reg_t registration() {
    static ggml_backend_reg reg = {
        GGML_BACKEND_API_VERSION,
        {
            [](ggml_backend_reg_t) { return name; },
            [](ggml_backend_reg_t) -> size_t { return has_operators() ? 1 : 0; },
            [](ggml_backend_reg_t r, size_t index) -> ggml_backend_dev_t {
                static ggml_backend_device device{ device_interface(), r, nullptr };
                return index == 0 ? &device : nullptr;
            },
            nullptr,
        },
        nullptr,
    };
    return &reg;
}
} // namespace

GGML_BACKEND_DL_IMPL(registration)
