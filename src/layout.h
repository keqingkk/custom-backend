#pragma once

#include "layout_api.h"

ggml_backend_dev_t layout_device(ggml_backend_reg_t reg, ggml_backend_device_i iface, size_t index);
bool is_layout_type(ggml_backend_buffer_type_t type);
bool layout_strict();
bool layout_trace();

inline bool layout_tensor(const ggml_tensor * tensor) {
    if (!tensor) return false;
    const auto * base = tensor->view_src ? tensor->view_src : tensor;
    return base->buffer && is_layout_type(base->buffer->buft);
}

bool layout_inputs(const ggml_tensor * node);
const layout_binding * layout_input(const ggml_tensor * tensor, const ggml_tensor * dst);
// Borrow the immutable CPU weight until the next exclusive write or buffer free.
ggml_status layout_standard(const ggml_tensor * tensor, const ggml_tensor * dst, ggml_tensor *& result);
