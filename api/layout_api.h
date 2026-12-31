#pragma once

#include "ggml-backend-impl.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CUSTOM_LAYOUT_ABI_VERSION 1u
#define CUSTOM_LAYOUT_SYMBOL "custom_layout_init"

struct layout_context {
    const struct ggml_tensor * tensor; // Logical metadata only, never dereference data.
    size_t logical_size;
};

struct layout_plan {
    size_t data_size;
    size_t metadata_size;
    size_t metadata_alignment; // Power of two, at most the descriptor alignment.
};

// Owned by the backend. Metadata is a public part of the format, unlike state.
struct layout_storage {
    void * data;
    size_t data_size;
    void * metadata;
    size_t metadata_size;
};

struct layout_view {
    const char * layout_id;
    uint32_t layout_version;
    const void * data;
    size_t data_size;
    const void * metadata;
    size_t metadata_size;
    size_t logical_size;
    size_t alignment;
};

// One binding per distinct custom input. Borrowed only during the callback.
struct layout_binding {
    const struct ggml_tensor * tensor;
    const struct layout_view * view;
    const struct layout_binding * next;
};

// Immutable module descriptor. Callbacks must not throw across the ABI.
// Build with CUSTOM_BACKEND_LAYOUTS=<source>, deploy in layouts/ and route
// weights using -ot '<pattern>=CustomLayout_<name>'. Only full contiguous
// weights can be bound directly. Views use logical offsets on standard copies.
// CUSTOM_CPU_LAYOUT_STRICT=1 forbids executor fallback. GGML's external read
// requests still return logical bytes and are logged in strict or trace mode.
// CUSTOM_CPU_LAYOUT_TRACE=1 traces initialization, reads, writes and execution.
struct custom_layout {
    uint32_t abi_version;
    size_t struct_size;
    int ggml_api_version;
    size_t tensor_size;
    const char * name;      // Deployment name, ASCII letters, digits, '_' or '-'.
    const char * layout_id; // Stable format shared with consuming operators.
    uint32_t layout_version;
    size_t alignment;
    uint32_t flags;         // Reserved, must be zero.

    // Pure, repeatable queries before allocation. Initial plan: {logical_size, 0, 1}.
    bool (*supports)(const struct layout_context * ctx);
    bool (*plan)(const struct layout_context * ctx, struct layout_plan * result);
    // Optional pair, once per base tensor. On failure init cleans up itself.
    bool (*init)(const struct layout_context * ctx, const struct layout_storage * storage, void ** state);
    // Infallible for all valid logical byte ranges, including partial blocks.
    // Writes are exclusive. Concurrent reads and forward calls are read-only.
    void (*write)(const struct layout_context * ctx, void * state, const struct layout_storage * storage,
                  const void * src, size_t offset, size_t size);
    void (*read)(const struct layout_context * ctx, const void * state, const struct layout_view * view,
                 void * dst, size_t offset, size_t size);
    void (*destroy)(void * state);
};

#if defined(_WIN32) && defined(CUSTOM_LAYOUT_BUILD)
__declspec(dllexport)
#elif defined(__GNUC__) && !defined(_WIN32)
__attribute__((visibility("default")))
#endif
const struct custom_layout * custom_layout_init(void);

#ifdef __cplusplus
}
#endif
