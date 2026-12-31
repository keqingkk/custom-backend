#include "allocator.h"
#include "loader.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>

namespace {
struct allocator_instance {
    const custom_allocator * api;
    void * ctx;

    explicit allocator_instance(const custom_allocator * plugin)
        : api(plugin), ctx(api->create ? api->create() : nullptr) {}

    ~allocator_instance() {
        if (!ctx) return;
        try {
            api->destroy(ctx);
        } catch (...) {
            std::fprintf(stderr, "CustomCPU: allocator %s destroy threw\n", api->name);
        }
    }
};

// A weight buffer may exist before, and outlive, every graph executor.
// Only live allocations hold strong references to the selected allocator.
std::shared_ptr<allocator_instance> acquire_instance(const custom_allocator * api) {
    static std::mutex mutex;
    static std::weak_ptr<allocator_instance> current;
    std::lock_guard<std::mutex> lock(mutex);
    if (auto instance = current.lock()) return instance;
    auto instance = std::make_shared<allocator_instance>(api);
    if (api->create && !instance->ctx) {
        std::fprintf(stderr, "CustomCPU: allocator %s create failed\n", api->name);
        return {};
    }
    current = instance;
    return instance;
}

struct allocation {
    std::shared_ptr<allocator_instance> owner;
    custom_memory_block block{};
    bool owned = false;

    ~allocation() {
        if (!owned) return;
        try {
            owner->api->deallocate(owner->ctx, &block);
        } catch (...) {
            std::fprintf(stderr, "CustomCPU: allocator %s deallocate threw\n", owner->api->name);
        }
    }
};

void * base(ggml_backend_buffer_t buffer) {
    return static_cast<allocation *>(buffer->context)->block.data;
}

ggml_backend_buffer_i buffer_interface() {
    ggml_backend_buffer_i iface{};
    iface.free_buffer = [](ggml_backend_buffer_t b) { delete static_cast<allocation *>(b->context); };
    iface.get_base = base;
    iface.clear = [](ggml_backend_buffer_t b, uint8_t value) {
        std::memset(base(b), value, b->size);
    };
    iface.memset_tensor = [](ggml_backend_buffer_t, ggml_tensor * t, uint8_t value, size_t off, size_t n) {
        std::memset(static_cast<char *>(t->data) + off, value, n);
    };
    iface.set_tensor = [](ggml_backend_buffer_t, ggml_tensor * t, const void * src, size_t off, size_t n) {
        std::memmove(static_cast<char *>(t->data) + off, src, n);
    };
    iface.get_tensor = [](ggml_backend_buffer_t, const ggml_tensor * t, void * dst, size_t off, size_t n) {
        std::memmove(dst, static_cast<const char *>(t->data) + off, n);
    };
    return iface;
}

ggml_backend_buffer_t allocate(ggml_backend_buffer_type_t type, size_t size, custom_memory_usage usage,
                               size_t requested_alignment = 1) {
    const auto & config = find_allocator();
    const auto * api = config.api;
    const size_t alignment = std::max(requested_alignment, ggml_backend_buft_get_alignment(type));
    if (size > config.max_size || size > PTRDIFF_MAX) {
        std::fprintf(stderr, "CustomCPU: allocator %s request too large (%zu bytes)\n", api->name, size);
        return nullptr;
    }
    try {
        auto mem = std::make_unique<allocation>();
        mem->owner = acquire_instance(api);
        if (!mem->owner) return nullptr;
        mem->owned = api->allocate(mem->owner->ctx, size, alignment, usage, &mem->block);
        if (!mem->owned) {
            std::fprintf(stderr, "CustomCPU: allocator %s failed (%zu bytes)\n", api->name, size);
            return nullptr;
        }
        const auto & block = mem->block;
        if (!block.data || block.size < size || reinterpret_cast<uintptr_t>(block.data) % alignment) {
            std::fprintf(stderr, "CustomCPU: allocator %s returned an invalid block\n", api->name);
            return nullptr;
        }
        // Rounded capacity and the private handle belong to the plugin. Expose
        // only the requested span to GGML, including for clear and scratch reuse.
        auto buffer = ggml_backend_buffer_init(type, buffer_interface(), mem.get(), size);
        if (buffer) mem.release();
        return buffer;
    } catch (...) {
        std::fprintf(stderr, "CustomCPU: allocator %s exception allocating %zu bytes\n", api->name, size);
        return nullptr;
    }
}

ggml_backend_buffer_type_i type_interface() {
    ggml_backend_buffer_type_i iface{};
    iface.get_name = [](ggml_backend_buffer_type_t) { return "CustomCPU"; };
    iface.alloc_buffer = [](ggml_backend_buffer_type_t type, size_t size) {
        return allocate(type, size, CUSTOM_MEMORY_GENERAL);
    };
    iface.get_alignment = [](ggml_backend_buffer_type_t) {
        const size_t cpu = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
        return std::max(find_allocator().api->alignment, cpu);
    };
    iface.get_max_size = [](ggml_backend_buffer_type_t) { return find_allocator().max_size; };
    iface.is_host = [](ggml_backend_buffer_type_t) { return true; };
    return iface;
}
} // namespace

ggml_backend_buffer_type_t allocator_buffer_type(ggml_backend_dev_t device) {
    if (!find_allocator().api) return ggml_backend_cpu_buffer_type();
    static ggml_backend_buffer_type type{type_interface(), device, nullptr};
    return &type;
}

ggml_backend_buffer_t allocate_workspace(ggml_backend_buffer_type_t type, size_t size) {
    if (!size || type == ggml_backend_cpu_buffer_type()) return ggml_backend_buft_alloc_buffer(type, size);
    return allocate(type, size, CUSTOM_MEMORY_WORKSPACE);
}

ggml_backend_buffer_t allocate_layout_storage(size_t size, size_t alignment, void ** data) {
    auto * cpu = ggml_backend_cpu_buffer_type();
    if (const auto * api = find_allocator().api) {
        auto * buffer = allocate(cpu, size, CUSTOM_MEMORY_GENERAL, std::max(alignment, api->alignment));
        if (buffer) *data = ggml_backend_buffer_get_base(buffer);
        return buffer;
    }
    const size_t pad = alignment > ggml_backend_buft_get_alignment(cpu) ? alignment - 1 : 0;
    if (size > PTRDIFF_MAX - pad) return nullptr;
    size_t space = size + pad;
    auto * buffer = ggml_backend_buft_alloc_buffer(cpu, space);
    if (!buffer) return nullptr;
    *data = ggml_backend_buffer_get_base(buffer);
    if (!std::align(alignment, size, *data, space)) {
        ggml_backend_buffer_free(buffer);
        return nullptr;
    }
    return buffer;
}
