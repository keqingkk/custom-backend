#pragma once

// Public format of this example. Each even-width F32 row is stored as
// [x[0], x[width/2], x[1], x[width/2+1], ...]. No per-row padding.
#include "layout_api.h"
#include <cstring>

namespace interleave {
constexpr char id[] = "custom.f32.interleave";
constexpr uint32_t version = 1;

inline size_t column(size_t i, size_t width) {
    const size_t half = width / 2;
    return i < half ? 2 * i : 2 * (i - half) + 1;
}

inline bool compatible(const layout_view * view, const ggml_tensor * t) {
    return view && view->layout_version == version && std::strcmp(view->layout_id, id) == 0 &&
           t->type == GGML_TYPE_F32 && t->ne[0] > 0 && t->ne[0] % 2 == 0 && ggml_is_contiguous(t) &&
           view->data_size == ggml_nbytes(t) && view->alignment >= alignof(float);
}
} // namespace interleave
