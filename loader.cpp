#include "loader.h"
#include "bridge/cpu_bridge.h"
#include "fusion.h"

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

enum class module_kind { op, pool, fusion, allocator };

bool valid_operator(const custom_operator * api, bool fused) {
    if (!api || api->abi_version != CUSTOM_OPERATOR_ABI_VERSION ||
        api->struct_size < sizeof(custom_operator) ||
        api->ggml_api_version != GGML_BACKEND_API_VERSION ||
        api->tensor_size != sizeof(ggml_tensor) || api->params_size != sizeof(ggml_compute_params) ||
        !api->name || !api->name[0] || !api->pattern || !api->supports || !api->forward) {
        return false;
    }
    if (fused) {
        if (api->pattern_size < 2 || api->pattern_size > CUSTOM_OPERATOR_MAX_NODES ||
            api->allow_fusion || (api->flags & ~(CUSTOM_OP_INFALLIBLE | CUSTOM_OP_ALLOW_EXACT_ALIAS))) {
            return false;
        }
        for (int i = 0; i < api->pattern_size; ++i) {
            if (!eligible_fusion_op(api->pattern[i])) return false;
        }
        return true;
    }
    if (api->pattern_size != 1 ||
        (api->flags & ~(CUSTOM_OP_INFALLIBLE | CUSTOM_OP_NATIVE_RMS_NORM_MUL | CUSTOM_OP_ALLOW_CUSTOM_FUSION))) {
        return false;
    }
    const auto op = api->pattern[0];
    return op > GGML_OP_NONE && op < GGML_OP_COUNT && !ggml_op_is_empty(op);
}

struct registry {
    std::array<const custom_operator *, GGML_OP_COUNT> ops{};
    std::array<std::vector<const custom_operator *>, GGML_OP_COUNT> fusions;
    size_t fusion_count = 0;
    const custom_threadpool * threadpool = nullptr;
    allocator_config allocator;
    size_t count = 0;

    bool load_operator(const module_ptr & handle, const char * filename, bool fused) {
        auto init = symbol<decltype(&custom_operator_init)>(handle, CUSTOM_OPERATOR_SYMBOL);
        if (!init) {
            std::fprintf(stderr, "CustomCPU: skipping %s, missing %s (rebuild for operator ABI %u)\n",
                         filename, CUSTOM_OPERATOR_SYMBOL, CUSTOM_OPERATOR_ABI_VERSION);
            return false;
        }
        const auto * api = init();
        if (!valid_operator(api, fused)) {
            std::fprintf(stderr, "CustomCPU: invalid operator ABI or pattern in %s/%s\n",
                         fused ? "fusions" : "operators", filename);
            return false;
        }
        const auto first = api->pattern[0];
        if (fused) {
            auto & entries = fusions[first];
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
        } else {
            if (ops[first]) {
                std::fprintf(stderr, "CustomCPU: skipping duplicate operator %s\n", filename);
                return false;
            }
            ops[first] = api;
            ++count;
        }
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

    bool load_allocator(const module_ptr & handle, const char * filename) {
        auto init = symbol<decltype(&custom_allocator_init)>(handle, CUSTOM_ALLOCATOR_SYMBOL);
        try {
            const auto * api = init ? init() : nullptr;
            if (!api || api->abi_version != CUSTOM_ALLOCATOR_ABI_VERSION ||
                api->struct_size < sizeof(custom_allocator) || !api->name || !api->name[0] ||
                !api->alignment || (api->alignment & (api->alignment - 1)) || api->alignment > PTRDIFF_MAX ||
                !api->allocate || !api->deallocate || (api->create == nullptr) != (api->destroy == nullptr)) {
                std::fprintf(stderr, "CustomCPU: incompatible allocator %s\n", filename);
                return false;
            }
            const size_t limit = api->get_max_size ? api->get_max_size() : SIZE_MAX;
            if (!limit) {
                std::fprintf(stderr, "CustomCPU: invalid allocator limit in %s\n", filename);
                return false;
            }
            allocator = {api, limit};
            std::fprintf(stderr, "CustomCPU: loaded allocator %s (%s)\n", api->name, filename);
            return true;
        } catch (...) {
            std::fprintf(stderr, "CustomCPU: allocator registration threw in %s\n", filename);
            return false;
        }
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
                if (kind == module_kind::allocator && allocator.api) {
                    std::fprintf(stderr, "CustomCPU: skipping extra allocator %s\n", filename.c_str());
                    continue;
                }
                auto handle = open_module(path);
                if (!handle) {
                    std::fprintf(stderr, "CustomCPU: cannot load %s\n", filename.c_str());
                    continue;
                }
                bool loaded = false;
                switch (kind) {
                    case module_kind::pool:      loaded = load_threadpool(handle, filename.c_str()); break;
                    case module_kind::allocator: loaded = load_allocator(handle, filename.c_str()); break;
                    case module_kind::op:
                    case module_kind::fusion:    loaded = load_operator(handle, filename.c_str(), kind == module_kind::fusion); break;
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
            scan(dir / "allocators", module_kind::allocator);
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

const std::vector<const custom_operator *> & fusion_candidates(ggml_op first) {
    return plugins().fusions[first];
}

bool has_fusions() {
    return plugins().fusion_count != 0;
}

const custom_operator * find_operator(const ggml_tensor * node) {
    const auto * api = plugins().ops[node->op];
    if (!api || !host_storage(node)) return nullptr;
    // GGML asks about const nodes before allocation. The ABI permits writes
    // only in forward(), never during capability queries.
    const operator_context ctx{&node, 1, const_cast<ggml_tensor *>(node), nullptr};
    return api->supports(&ctx) ? api : nullptr;
}

const char * plan_operator(operator_match & match, int capacity) {
    auto & plan = match.plan;
    plan = {0, 1, capacity};
    if (match.plugin->plan && !match.plugin->plan(&match.context, capacity, &plan)) {
        return "plan declined";
    }
    if (plan.n_tasks < 1 || plan.n_tasks > capacity) return "invalid task count";
    if (!plan.alignment || (plan.alignment & (plan.alignment - 1)) ||
        plan.alignment > PTRDIFF_MAX || plan.work_size > PTRDIFF_MAX - (plan.alignment - 1)) {
        return "invalid workspace";
    }
    return nullptr;
}

const custom_threadpool * find_threadpool() {
    return plugins().threadpool;
}

const allocator_config & find_allocator() {
    return plugins().allocator;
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
    return get ? get(CUSTOM_BRIDGE_ABI_VERSION, GGML_BACKEND_API_VERSION, sizeof(ggml_tensor),
                     sizeof(ggml_cgraph), sizeof(ggml_compute_params)) : nullptr;
}
