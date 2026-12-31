#pragma once

#include "ggml-backend.h"

// Only the storage device publishes this type. Compute keeps the CPU default.
ggml_backend_buffer_type_t allocator_buffer_type(ggml_backend_dev_t device);
ggml_backend_buffer_t allocate_workspace(ggml_backend_buffer_type_t type, size_t size);
// Private backing block. Only the layout buffer is published to GGML.
ggml_backend_buffer_t allocate_layout_storage(size_t size, size_t alignment, void ** base);
