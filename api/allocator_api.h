#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CUSTOM_ALLOCATOR_ABI_VERSION 1u
#define CUSTOM_ALLOCATOR_SYMBOL "custom_allocator_init"

enum custom_memory_usage {
    CUSTOM_MEMORY_GENERAL   = 0, // GGML may assign a more specific usage later.
    CUSTOM_MEMORY_WORKSPACE = 1, // Shared scratch for operator and fusion plugins.
};

struct custom_memory_block {
    void * data;   // Contiguous writable host bytes. The backend controls their layout.
    size_t size;   // Usable bytes starting at data, at least the requested size.
    void * handle; // Private release information, never interpreted by the backend.
};

// The descriptor is immutable and remains valid for the lifetime of the module.
// Callbacks must be thread-safe and must not throw across the module boundary.
struct custom_allocator {
    uint32_t abi_version;
    size_t struct_size;
    const char * name;
    size_t alignment; // Minimum alignment, a nonzero power of two.

    // Optional pair. NULL from create means failure. Stateless plugins get NULL ctx.
    void * (*create)(void);
    // On false, clean up internally. On true, ownership transfers to the backend.
    bool (*allocate)(void * ctx, size_t size, size_t alignment,
                     enum custom_memory_usage usage, struct custom_memory_block * block);
    // Called once for each successful allocate, including rejected output blocks.
    void (*deallocate)(void * ctx, const struct custom_memory_block * block);
    void (*destroy)(void * ctx);
    // Optional, queried before create. Stable single-allocation limit in bytes.
    size_t (*get_max_size)(void);
};

#if defined(_WIN32) && defined(CUSTOM_ALLOCATOR_BUILD)
__declspec(dllexport)
#elif defined(__GNUC__) && !defined(_WIN32)
__attribute__((visibility("default")))
#endif
const struct custom_allocator * custom_allocator_init(void);

#ifdef __cplusplus
}
#endif
