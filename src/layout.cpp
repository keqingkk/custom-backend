#include "layout.h"
#include "allocator.h"
#include "loader.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace {
bool enabled(const char * key) {
    const char * value = std::getenv(key);
    return value && std::strcmp(value, "1") == 0;
}

using buffer_ptr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

struct weight {
    const custom_layout * api;
    // Keep metadata valid even when the GGML context is destroyed before the buffer.
    ggml_tensor logical;
    layout_context ctx;
    layout_storage storage;
    layout_view view;
    layout_binding binding;
    size_t span;
    void * state = nullptr;
    bool initialized = false;

    std::mutex mutex;
    buffer_ptr cache{nullptr, ggml_backend_buffer_free};
    ggml_tensor standard{};

    weight(const custom_layout * plugin, ggml_tensor * tensor, layout_storage bytes, size_t alignment, size_t size)
        : api(plugin), logical(*tensor), ctx{&logical, ggml_nbytes(tensor)}, storage(bytes),
          view{api->layout_id, api->layout_version, bytes.data, bytes.data_size, bytes.metadata,
               bytes.metadata_size, ctx.logical_size, alignment}, binding{tensor, &view, nullptr}, span(size) {
        logical.data = nullptr;
        logical.buffer = nullptr;
        logical.extra = nullptr;
    }

    ~weight() {
        if (initialized && api->destroy) api->destroy(state);
    }

    bool contains(size_t offset, size_t size) const {
        return offset <= ctx.logical_size && size <= ctx.logical_size - offset;
    }

    bool overlaps(const ggml_tensor * dst) const {
        if (!dst->data) return false; // A scheduler probe, checked again before submission.
        const auto a = reinterpret_cast<uintptr_t>(storage.data);
        const auto b = reinterpret_cast<uintptr_t>(dst->data);
        return a < b ? b - a < span : a - b < ggml_nbytes(dst);
    }

    void write(const void * src, size_t offset, size_t size) {
        cache.reset();
        api->write(&ctx, state, &storage, src, offset, size);
    }

    void read(void * dst, size_t offset, size_t size) const {
        api->read(&ctx, state, &view, dst, offset, size);
    }
};

struct layout_buffer {
    buffer_ptr backing{nullptr, ggml_backend_buffer_free};
    void * base = nullptr;
    // Destroy tensor states before releasing their backing allocation.
    std::map<uintptr_t, weight> weights;
};

struct layout_backend {
    const custom_layout * api;
    std::string device_name;
    std::string buffer_name;
    size_t alignment;
    ggml_backend_device device;
    ggml_backend_buffer_type type;

    layout_backend(const custom_layout * plugin, ggml_backend_reg_t reg, ggml_backend_device_i iface);
};

layout_backend & backend(ggml_backend_buffer_type_t type) {
    return *static_cast<layout_backend *>(type->context);
}

layout_buffer & contents(ggml_backend_buffer_t buffer) {
    return *static_cast<layout_buffer *>(buffer->context);
}

weight * lookup(const ggml_tensor * tensor) {
    const auto * base = tensor->view_src ? tensor->view_src : tensor;
    if (!layout_tensor(base) || !base->buffer->context || !base->data) return nullptr;
    auto & entries = contents(base->buffer).weights;
    auto it = entries.find(reinterpret_cast<uintptr_t>(base->data));
    if (it == entries.end()) return nullptr;
    auto & entry = it->second;
    if (base != entry.binding.tensor || !entry.contains(tensor->view_offs, ggml_nbytes(tensor))) return nullptr;
    return &entry;
}

struct allocation_plan {
    layout_plan format;
    size_t metadata_offset;
    size_t size;
};

// get_alloc_size has no error channel. Repeat the same pure query in init_tensor,
// where an unsupported override or an invalid plan can fail the model load.
bool plan_weight(const layout_backend & owner, const ggml_tensor * tensor, allocation_plan & result) {
    if (tensor->op != GGML_OP_NONE || tensor->view_src || tensor->view_offs || ggml_is_empty(tensor) ||
        !ggml_is_contiguous(tensor)) return false;
    // Expose identical metadata before and after GGML assigns a buffer address.
    auto logical = *tensor;
    logical.data = nullptr;
    logical.buffer = nullptr;
    logical.extra = nullptr;
    const layout_context ctx{&logical, ggml_nbytes(tensor)};
    auto & p = result.format;
    p = {ctx.logical_size, 0, 1};
    try {
        if (!owner.api->supports(&ctx) || !owner.api->plan(&ctx, &p)) return false;
    } catch (...) {
        std::fprintf(stderr, "CustomCPU: layout %s planning threw for %s\n", owner.api->name, tensor->name);
        return false;
    }
    const size_t a = p.metadata_alignment;
    if (!a || (a & (a - 1)) || a > owner.api->alignment || !p.data_size ||
        p.data_size > PTRDIFF_MAX - (a - 1)) return false;
    result.metadata_offset = (p.data_size + a - 1) & ~(a - 1);
    if (p.metadata_size > PTRDIFF_MAX - result.metadata_offset) return false;
    const size_t used = p.metadata_size ? result.metadata_offset + p.metadata_size : p.data_size;
    result.size = std::max(ctx.logical_size, used);
    return result.size <= PTRDIFF_MAX - (owner.alignment - 1) && result.size <= find_allocator().max_size;
}

ggml_status init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    if (tensor->view_src) return lookup(tensor) ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    const auto & owner = backend(buffer->buft);
    auto & data = contents(buffer);
    allocation_plan plan{};
    if (!plan_weight(owner, tensor, plan)) {
        std::fprintf(stderr, "CustomCPU: layout %s rejected weight %s or its storage plan\n",
                     owner.api->name, tensor->name);
        return GGML_STATUS_FAILED;
    }
    const auto address = reinterpret_cast<uintptr_t>(tensor->data);
    const auto start = reinterpret_cast<uintptr_t>(data.base);
    if (address < start || address % owner.alignment || plan.size > buffer->size ||
        address - start > buffer->size - plan.size) return GGML_STATUS_FAILED;

    const auto next = data.weights.lower_bound(address);
    if (next != data.weights.end() && next->first - address < plan.size) return GGML_STATUS_FAILED;
    if (next != data.weights.begin()) {
        const auto prev = std::prev(next);
        if (address - prev->first < prev->second.span) return GGML_STATUS_FAILED;
    }
    const auto & format = plan.format;
    layout_storage storage{tensor->data, format.data_size, nullptr, format.metadata_size};
    if (format.metadata_size) storage.metadata = static_cast<char *>(tensor->data) + plan.metadata_offset;
    try {
        auto it = data.weights.try_emplace(next, address, owner.api, tensor, storage, owner.alignment, plan.size);
        auto & w = it->second;
        if (w.api->init && !w.api->init(&w.ctx, &w.storage, &w.state)) {
            data.weights.erase(it);
            std::fprintf(stderr, "CustomCPU: layout %s failed to initialize %s\n", owner.api->name, tensor->name);
            return GGML_STATUS_FAILED;
        }
        w.initialized = true;
        if (layout_trace()) {
            std::fprintf(stderr, "CustomCPU layout init %s format=%s logical=%zu physical=%zu metadata=%zu\n",
                         tensor->name, w.view.layout_id, w.ctx.logical_size, plan.size, format.metadata_size);
        }
        return GGML_STATUS_SUCCESS;
    } catch (const std::bad_alloc &) {
        return GGML_STATUS_ALLOC_FAILED;
    } catch (...) {
        std::fprintf(stderr, "CustomCPU: layout %s initialization threw for %s\n", owner.api->name, tensor->name);
        return GGML_STATUS_FAILED;
    }
}

ggml_backend_buffer_i buffer_interface() {
    ggml_backend_buffer_i iface{};
    iface.get_base = [](ggml_backend_buffer_t b) { return contents(b).base; };
    iface.free_buffer = [](ggml_backend_buffer_t b) { delete static_cast<layout_buffer *>(b->context); };
    iface.init_tensor = init_tensor;
    iface.set_tensor = [](ggml_backend_buffer_t, ggml_tensor * t, const void * src, size_t off, size_t n) {
        auto * w = lookup(t);
        GGML_ASSERT(w && off <= ggml_nbytes(t) && n <= ggml_nbytes(t) - off);
        w->write(src, t->view_offs + off, n);
        if (layout_trace()) std::fprintf(stderr, "CustomCPU layout write %s offset=%zu bytes=%zu\n",
                                         w->logical.name, t->view_offs + off, n);
    };
    iface.get_tensor = [](ggml_backend_buffer_t, const ggml_tensor * t, void * dst, size_t off, size_t n) {
        const auto * w = lookup(t);
        GGML_ASSERT(w && off <= ggml_nbytes(t) && n <= ggml_nbytes(t) - off);
        // GGML does not distinguish explicit reads from copies made by the outer scheduler.
        if (layout_trace() || layout_strict()) {
            std::fprintf(stderr, "CustomCPU layout external read %s offset=%zu bytes=%zu strict=%d\n",
                         w->logical.name, t->view_offs + off, n, int(layout_strict()));
        }
        w->read(dst, t->view_offs + off, n);
    };
    iface.clear = [](ggml_backend_buffer_t b, uint8_t value) {
        // Clear logical bytes through the codec, preserving format-specific headers.
        unsigned char chunk[4096];
        std::memset(chunk, value, sizeof(chunk));
        for (auto & entry : contents(b).weights) {
            auto & w = entry.second;
            for (size_t off = 0; off < w.ctx.logical_size; off += sizeof(chunk)) {
                w.write(chunk, off, std::min(sizeof(chunk), w.ctx.logical_size - off));
            }
        }
    };
    return iface;
}

ggml_backend_buffer_t allocate_buffer(ggml_backend_buffer_type_t type, size_t size) {
    if (size > PTRDIFF_MAX || size > find_allocator().max_size) return nullptr;
    try {
        auto data = std::make_unique<layout_buffer>();
        data->backing.reset(allocate_layout_storage(size, backend(type).alignment, &data->base));
        if (!data->backing) return nullptr;
        auto * buffer = ggml_backend_buffer_init(type, buffer_interface(), data.get(), size);
        if (buffer) data.release();
        return buffer;
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
}

layout_backend::layout_backend(const custom_layout * plugin, ggml_backend_reg_t reg, ggml_backend_device_i iface)
    : api(plugin), device_name(std::string("CustomCPULayout_") + api->name),
      buffer_name(std::string("CustomLayout_") + api->name),
      alignment(std::max(api->alignment, ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()))),
      device{iface, reg, this}, type{{}, &device, this} {
    if (const auto * allocator = find_allocator().api) alignment = std::max(alignment, allocator->alignment);
    device.iface.get_name = [](ggml_backend_dev_t d) {
        return static_cast<layout_backend *>(d->context)->device_name.c_str();
    };
    device.iface.get_description = [](ggml_backend_dev_t) { return "CustomCPU weight layout (no compute)"; };
    device.iface.get_buffer_type = [](ggml_backend_dev_t d) {
        return &static_cast<layout_backend *>(d->context)->type;
    };
    device.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor *) { return false; };
    device.iface.supports_buft = [](ggml_backend_dev_t d, ggml_backend_buffer_type_t t) {
        return t == &static_cast<layout_backend *>(d->context)->type;
    };
    type.iface.get_name = [](ggml_backend_buffer_type_t t) { return backend(t).buffer_name.c_str(); };
    type.iface.alloc_buffer = allocate_buffer;
    type.iface.get_alignment = [](ggml_backend_buffer_type_t t) { return backend(t).alignment; };
    type.iface.get_max_size = [](ggml_backend_buffer_type_t) {
        return std::min<size_t>(PTRDIFF_MAX, find_allocator().max_size);
    };
    type.iface.get_alloc_size = [](ggml_backend_buffer_type_t t, const ggml_tensor * tensor) {
        allocation_plan plan{};
        return plan_weight(backend(t), tensor, plan) ? plan.size : ggml_nbytes(tensor);
    };
    type.iface.is_host = [](ggml_backend_buffer_type_t) { return false; };
}
} // namespace

ggml_backend_dev_t layout_device(ggml_backend_reg_t reg, ggml_backend_device_i iface, size_t index) {
    static const auto devices = [reg, iface] {
        std::vector<std::unique_ptr<layout_backend>> result;
        for (const auto * api : find_layouts()) result.emplace_back(std::make_unique<layout_backend>(api, reg, iface));
        return result;
    }();
    return index < devices.size() ? &devices[index]->device : nullptr;
}

bool is_layout_type(ggml_backend_buffer_type_t type) {
    return type && type->iface.alloc_buffer == allocate_buffer;
}

bool layout_strict() {
    static const bool active = enabled("CUSTOM_CPU_LAYOUT_STRICT");
    return active;
}

bool layout_trace() {
    static const bool active = enabled("CUSTOM_CPU_LAYOUT_TRACE");
    return active;
}

bool layout_inputs(const ggml_tensor * node) {
    for (const auto * src : node->src) {
        if (layout_tensor(src)) return true;
    }
    return false;
}

const layout_binding * layout_input(const ggml_tensor * tensor, const ggml_tensor * dst) {
    const auto * w = lookup(tensor);
    return w && !tensor->view_src && !w->overlaps(dst) ? &w->binding : nullptr;
}

ggml_status layout_standard(const ggml_tensor * tensor, const ggml_tensor * dst, ggml_tensor *& result) {
    auto * w = lookup(tensor);
    if (!w || w->overlaps(dst) || layout_strict()) {
        std::fprintf(stderr, "CustomCPU: cannot restore weight %s (strict=%d)\n",
                     tensor->name, int(layout_strict()));
        return GGML_STATUS_FAILED;
    }
    std::lock_guard<std::mutex> lock(w->mutex);
    if (!w->cache) {
        void * base = nullptr;
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
        buffer_ptr buffer(allocate_layout_storage(w->ctx.logical_size, alignment, &base), ggml_backend_buffer_free);
        if (!buffer) return GGML_STATUS_ALLOC_FAILED;
        w->standard = w->logical;
        auto status = ggml_backend_tensor_alloc(buffer.get(), &w->standard, base);
        if (status != GGML_STATUS_SUCCESS) return status;
        w->read(w->standard.data, 0, w->ctx.logical_size);
        w->cache = std::move(buffer);
        if (layout_trace()) std::fprintf(stderr, "CustomCPU layout cached %s bytes=%zu\n",
                                         w->logical.name, w->ctx.logical_size);
    }
    result = &w->standard;
    return GGML_STATUS_SUCCESS;
}
