#include "loader.h"
#include "bridge/cpu_bridge.h"
#include "cpu_kernel_api.h"
#include "fusion.h"
#include "operator_features.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <vector>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {
namespace fs = std::filesystem;

#ifdef _WIN32
using module_ptr = std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)>;
module_ptr open_module(const fs::path & path) {
    return module_ptr(LoadLibraryExW(path.c_str(), nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS), FreeLibrary);
}
#else
using module_ptr = std::unique_ptr<void, decltype(&dlclose)>;
module_ptr open_module(const fs::path & path) {
    return module_ptr(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL), dlclose);
}
#endif

template <typename T>
T symbol(const module_ptr & handle, const char * name) {
#ifdef _WIN32
    return reinterpret_cast<T>(GetProcAddress(handle.get(), name));
#else
    return reinterpret_cast<T>(dlsym(handle.get(), name));
#endif
}

// Use this module's own location, even when llama-cli starts in another directory.
fs::path module_directory() {
    static int anchor;
#ifdef _WIN32
    HMODULE module = nullptr;
    const DWORD flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                        GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    if (!GetModuleHandleExW(flags, reinterpret_cast<LPCWSTR>(&anchor), &module)) {
        return {};
    }
    std::wstring path(32768, L'\0');
    const DWORD length = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
    if (!length || length >= path.size()) {
        return {};
    }
    path.resize(length);
    return fs::path(path).parent_path();
#else
    Dl_info info{};
    if (!dladdr(&anchor, &info) || !info.dli_fname) {
        return {};
    }
    return fs::absolute(info.dli_fname).parent_path();
#endif
}

template <typename T>
bool compatible(const T * api) {
    return api && api->ggml_api_version == GGML_BACKEND_API_VERSION &&
           api->tensor_size == sizeof(ggml_tensor);
}

struct op_features {
    uint32_t flags = 0;
    custom_op_allow_fusion_fn allow = nullptr;

    bool permits(const custom_fusion * fusion) const {
        if (!fusion) return (flags & CUSTOM_OP_NATIVE_RMS_NORM_MUL) != 0;
        return allow ? allow(fusion) : (flags & CUSTOM_OP_ALLOW_CUSTOM_FUSION) != 0;
    }
};

enum class module_kind { op, pool, fusion };

struct registry {
    std::array<const custom_op *, GGML_OP_COUNT> ops{};
    std::array<const custom_cpu_kernel *, GGML_OP_COUNT> kernels{};
    std::array<op_features, GGML_OP_COUNT> range_features{};
    std::array<op_features, GGML_OP_COUNT> kernel_features{};
    std::array<std::vector<const custom_fusion *>, GGML_OP_COUNT> fusions;
    size_t fusion_count = 0;
    const custom_threadpool * threadpool = nullptr;
    size_t count = 0;

    op_features load_features(const module_ptr & handle) {
        const auto get = symbol<custom_op_features_fn>(handle, "custom_op_features");
        return {get ? get() : 0u, symbol<custom_op_allow_fusion_fn>(handle, "custom_op_allow_fusion")};
    }

    bool load_fusion(const module_ptr & handle, const char * filename) {
        auto init = symbol<decltype(&custom_fusion_init)>(handle, "custom_fusion_init");
        const auto * api = init ? init() : nullptr;
        if (!valid_fusion(api)) {
            std::fprintf(stderr, "CustomCPU: incompatible fusion %s\n", filename);
            return false;
        }
        auto & entries = fusions[api->pattern[0]];
        for (const auto * entry : entries) {
            if (entry->pattern_size == api->pattern_size &&
                std::equal(api->pattern, api->pattern + api->pattern_size, entry->pattern)) {
                std::fprintf(stderr, "CustomCPU: skipping duplicate fusion pattern %s\n", filename);
                return false;
            }
        }
        entries.push_back(api);
        ++fusion_count;
        std::fprintf(stderr, "CustomCPU: loaded fusion %s (%s)\n", api->name, filename);
        return true;
    }

    bool load_operator(const module_ptr & handle, const char * filename) {
        auto cpu_init = symbol<decltype(&custom_cpu_kernel_init)>(handle, "custom_cpu_kernel_init");
        if (cpu_init) {
            const auto * kernel = cpu_init();
            if (!compatible(kernel) || kernel->params_size != sizeof(ggml_compute_params) ||
                kernel->op <= GGML_OP_NONE || kernel->op >= GGML_OP_COUNT ||
                !kernel->forward || !kernel->plan) {
                std::fprintf(stderr, "CustomCPU: incompatible CPU kernel %s\n", filename);
                return false;
            }
            if (kernels[kernel->op]) {
                std::fprintf(stderr, "CustomCPU: skipping duplicate CPU kernel %s\n", filename);
                return false;
            }
            kernel_features[kernel->op] = load_features(handle);
            kernels[kernel->op] = kernel;
            ++count;
            return true;
        }
        auto init = symbol<decltype(&custom_op_init)>(handle, "custom_op_init");
        const auto * op = init ? init() : nullptr;
        if (!compatible(op) || op->op <= GGML_OP_NONE || op->op >= GGML_OP_COUNT ||
            !op->supports || !op->get_task_info || !op->compute) {
            std::fprintf(stderr, "CustomCPU: incompatible operator %s\n", filename);
            return false;
        }
        if (ops[op->op]) {
            std::fprintf(stderr, "CustomCPU: skipping duplicate operator %s\n", filename);
            return false;
        }
        range_features[op->op] = load_features(handle);
        ops[op->op] = op;
        ++count;
        return true;
    }

    bool load_threadpool(const module_ptr & handle, const char * filename) {
        auto init = symbol<decltype(&custom_threadpool_init)>(handle, "custom_threadpool_init");
        const auto * api = init ? init() : nullptr;
        if (!api || api->abi_version != CUSTOM_THREADPOOL_ABI_VERSION ||
            api->struct_size < sizeof(custom_threadpool) ||
            !api->create || !api->run_team || !api->destroy) {
            std::fprintf(stderr, "CustomCPU: incompatible threadpool %s\n", filename);
            return false;
        }
        threadpool = api;
        return true;
    }

    void scan(const fs::path & dir, module_kind kind) {
        try {
            if (!fs::is_directory(dir)) {
                return;
            }
            std::vector<fs::path> paths;
            for (const auto & entry : fs::directory_iterator(dir)) {
                if (entry.path().extension() == CUSTOM_OP_SUFFIX &&
                    !entry.is_symlink() && entry.is_regular_file()) {
                    paths.push_back(entry.path());
                }
            }
            std::sort(paths.begin(), paths.end());
            for (const auto & path : paths) {
                const auto filename = path.filename().u8string();
                if (kind == module_kind::pool && threadpool) {
                    std::fprintf(stderr, "CustomCPU: skipping extra threadpool %s\n", filename.c_str());
                    continue;
                }
                auto handle = open_module(path);
                if (!handle) {
                    std::fprintf(stderr, "CustomCPU: cannot load %s\n", filename.c_str());
                    continue;
                }
                bool loaded = false;
                switch (kind) {
                    case module_kind::op:     loaded = load_operator(handle, filename.c_str()); break;
                    case module_kind::pool:   loaded = load_threadpool(handle, filename.c_str()); break;
                    case module_kind::fusion: loaded = load_fusion(handle, filename.c_str()); break;
                }
                if (loaded) {
                    // Callback pointers remain valid for the process lifetime.
                    handle.release();
                    if (kind == module_kind::pool) std::fprintf(stderr, "CustomCPU: loaded %s\n", filename.c_str());
                }
            }
        } catch (const std::exception & error) {
            std::fprintf(stderr, "CustomCPU: %s\n", error.what());
        }
    }

    registry() {
        const auto dir = module_directory();
        if (!dir.empty()) {
            scan(dir / "operators", module_kind::op);
            scan(dir / "threadpools", module_kind::pool);
            scan(dir / "fusions", module_kind::fusion);
        }
        if (count) {
            std::fprintf(stderr, "CustomCPU: loaded %zu operator modules\n", count);
        } else {
            std::fprintf(stderr, "CustomCPU: no single-operator plugins\n");
        }
    }
};

const registry & plugins() {
    static const registry instance;
    return instance;
}

} // namespace

bool host_storage(const ggml_tensor * node) {
    // CPU-specific packed buffers must be interpreted by their native kernels.
    // The plugin ABI expects ordinary host tensor storage.
    auto host = [](const ggml_tensor * t) {
        const auto * base = t->view_src ? t->view_src : t;
        return !base->buffer || ggml_backend_buffer_is_host(base->buffer);
    };
    if (!host(node)) return false;
    for (auto * src : node->src) {
        if (src && !host(src)) return false;
    }
    return true;
}

const std::vector<const custom_fusion *> & fusion_candidates(ggml_op first) {
    return plugins().fusions[first];
}

bool has_fusions() {
    return plugins().fusion_count != 0;
}

bool allows_fusion(const ggml_tensor * node, bool has_pool, const custom_fusion * fusion) {
    // Use the same selection as ordinary execution. An unrelated installed
    // implementation must not veto a matching implementation's decision.
    if (find_operator(node)) return plugins().range_features[node->op].permits(fusion);
    if (has_pool && find_cpu_kernel(node)) return plugins().kernel_features[node->op].permits(fusion);
    return true;
}

bool range_op_is_infallible(ggml_op op) {
    return (plugins().range_features[op].flags & CUSTOM_OP_INFALLIBLE) != 0;
}

const custom_op * find_operator(const ggml_tensor * node) {
    const auto & registry = plugins();
    const auto * op = registry.ops[node->op];
    return op && host_storage(node) && op->supports(node) ? op : nullptr;
}

const custom_cpu_kernel * find_cpu_kernel(const ggml_tensor * node) {
    const auto * kernel = plugins().kernels[node->op];
    return kernel && host_storage(node) ? kernel : nullptr;
}

const custom_threadpool * find_threadpool() {
    return plugins().threadpool;
}

// Resolve against the actual CPU module, even when the host uses a custom path.
// The CPU registry keeps that module alive for as long as its backend is in use.
const custom_cpu_bridge * find_cpu_bridge(ggml_backend_reg_t cpu) {
    auto * anchor = ggml_backend_reg_get_proc_address(cpu, "ggml_threadpool_new");
    if (!anchor) return nullptr;
#ifdef _WIN32
    HMODULE module = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(anchor), &module)) return nullptr;
    auto get = reinterpret_cast<custom_bridge_query>(GetProcAddress(module, CUSTOM_BRIDGE_SYMBOL));
#else
    Dl_info info{};
    if (!dladdr(anchor, &info) || !info.dli_fname) return nullptr;
    module_ptr module(dlopen(info.dli_fname, RTLD_NOW | RTLD_LOCAL), dlclose);
    if (!module) return nullptr;
    auto get = symbol<custom_bridge_query>(module, CUSTOM_BRIDGE_SYMBOL);
#endif
    return get ? get(GGML_BACKEND_API_VERSION, sizeof(ggml_tensor),
                     sizeof(ggml_cgraph), sizeof(ggml_compute_params)) : nullptr;
}
