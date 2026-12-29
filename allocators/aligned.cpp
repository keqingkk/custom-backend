#include "allocator_api.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>

namespace {
struct counters {
    std::atomic<size_t> general{0};
    std::atomic<size_t> workspace{0};
    std::atomic<size_t> released{0};
};

void * create() {
    return new (std::nothrow) counters;
}

size_t get_max_size() {
    return PTRDIFF_MAX;
}

bool allocate(void * ctx, size_t size, size_t alignment, custom_memory_usage usage, custom_memory_block * block) {
    if (!size || !alignment || size > get_max_size() || alignment - 1 > get_max_size() - size) return false;
    size_t space = size + (alignment - 1);
    void * raw = std::malloc(space);
    if (!raw) return false;
    void * data = raw;
    if (!std::align(alignment, size, data, space)) {
        std::free(raw);
        return false;
    }
    // Keep the original malloc address even when the usable span starts later.
    *block = {data, space, raw};
    auto & stats = *static_cast<counters *>(ctx);
    auto & count = usage == CUSTOM_MEMORY_WORKSPACE ? stats.workspace : stats.general;
    count.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void deallocate(void * ctx, const custom_memory_block * block) {
    std::free(block->handle);
    static_cast<counters *>(ctx)->released.fetch_add(1, std::memory_order_relaxed);
}

void destroy(void * ctx) {
    auto * stats = static_cast<counters *>(ctx);
    std::fprintf(stderr, "aligned: general=%zu workspace=%zu released=%zu\n",
                 stats->general.load(), stats->workspace.load(), stats->released.load());
    delete stats;
}
} // namespace

extern "C" const custom_allocator * custom_allocator_init() {
    static const custom_allocator api = {
        CUSTOM_ALLOCATOR_ABI_VERSION, sizeof(custom_allocator), "aligned", 64,
        create, allocate, deallocate, destroy, get_max_size,
    };
    return &api;
}
