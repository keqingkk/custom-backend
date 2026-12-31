#include "interleave.h"

#include <algorithm>

namespace {
bool supports(const layout_context * ctx) {
    const auto * t = ctx->tensor;
    return t->type == GGML_TYPE_F32 && t->ne[0] > 0 && t->ne[0] % 2 == 0 && ggml_is_contiguous(t);
}

// Offset and length are logical bytes. A chunk can start or end inside a float.
template<bool writing>
void transfer(size_t width, unsigned char * dst, const unsigned char * src, size_t offset, size_t size) {
    for (size_t done = 0; done < size;) {
        const size_t pos = offset + done;
        const size_t index = pos / sizeof(float);
        const size_t byte = pos % sizeof(float);
        const size_t col = index % width;
        const size_t physical = (index - col + interleave::column(col, width)) * sizeof(float) + byte;
        const size_t n = std::min(sizeof(float) - byte, size - done);
        std::memcpy(dst + (writing ? physical : done), src + (writing ? done : physical), n);
        done += n;
    }
}
} // namespace

extern "C" const custom_layout * custom_layout_init() {
    static const custom_layout api = {
        CUSTOM_LAYOUT_ABI_VERSION, sizeof(custom_layout), GGML_BACKEND_API_VERSION, sizeof(ggml_tensor),
        "interleave", interleave::id, interleave::version, 64, 0, supports,
        [](const layout_context *, layout_plan *) { return true; }, nullptr,
        [](const layout_context * ctx, void *, const layout_storage * storage,
           const void * src, size_t offset, size_t size) {
            transfer<true>(ctx->tensor->ne[0], static_cast<unsigned char *>(storage->data),
                           static_cast<const unsigned char *>(src), offset, size);
        },
        [](const layout_context * ctx, const void *, const layout_view * view,
           void * dst, size_t offset, size_t size) {
            transfer<false>(ctx->tensor->ne[0], static_cast<unsigned char *>(dst),
                            static_cast<const unsigned char *>(view->data), offset, size);
        },
        nullptr
    };
    return &api;
}
