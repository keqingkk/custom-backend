#include "loader.h"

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

struct registry {
    std::array<const custom_op_v2 *, GGML_OP_COUNT> ops{};
    const custom_scheduler_v1 * scheduler = nullptr;
    size_t count = 0;

    bool load_operator(const module_ptr & handle, const char * filename) {
        auto init = symbol<decltype(&custom_op_init_v2)>(handle, "custom_op_init_v2");
        const auto * op = init ? init() : nullptr;
        if (!compatible(op) || op->op <= GGML_OP_NONE || op->op >= GGML_OP_COUNT ||
            !op->supports || !op->compute || (op->n_tasks != GGML_N_TASKS_MAX && op->n_tasks < 1)) {
            std::fprintf(stderr, "CustomCPU: incompatible operator %s\n", filename);
            return false;
        }
        if (ops[op->op]) {
            std::fprintf(stderr, "CustomCPU: skipping duplicate operator %s\n", filename);
            return false;
        }
        ops[op->op] = op;
        ++count;
        return true;
    }

    bool load_scheduler(const module_ptr & handle, const char * filename) {
        auto init = symbol<decltype(&custom_scheduler_init_v1)>(handle, "custom_scheduler_init_v1");
        const auto * api = init ? init() : nullptr;
        if (!compatible(api) || !api->init || !api->dispatch || !api->destroy) {
            std::fprintf(stderr, "CustomCPU: incompatible scheduler %s\n", filename);
            return false;
        }
        scheduler = api;
        return true;
    }

    void scan(const fs::path & dir, bool scheduling) {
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
                if (scheduling && scheduler) {
                    std::fprintf(stderr, "CustomCPU: skipping extra scheduler %s\n", filename.c_str());
                    continue;
                }
                auto handle = open_module(path);
                if (!handle) {
                    std::fprintf(stderr, "CustomCPU: cannot load %s\n", filename.c_str());
                    continue;
                }
                if (scheduling ? load_scheduler(handle, filename.c_str()) : load_operator(handle, filename.c_str())) {
                    // Callback pointers remain valid for the process lifetime.
                    handle.release();
                    std::fprintf(stderr, "CustomCPU: loaded %s\n", filename.c_str());
                }
            }
        } catch (const std::exception & error) {
            std::fprintf(stderr, "CustomCPU: %s\n", error.what());
        }
    }

    registry() {
        const auto dir = module_directory();
        if (!dir.empty()) {
            scan(dir / "operators", false);
            if (count) {
                scan(dir / "schedulers", true);
            }
        }
        if (!count) {
            std::fprintf(stderr, "CustomCPU: no operators loaded, using native backends\n");
        }
    }
};

const registry & plugins() {
    static const registry instance;
    return instance;
}

} // namespace

bool has_operators() {
    return plugins().count > 0;
}

const custom_op_v2 * find_operator(const ggml_tensor * node) {
    const auto * op = plugins().ops[node->op];
    return op && op->supports(node) ? op : nullptr;
}

const custom_scheduler_v1 * find_scheduler() {
    return plugins().scheduler;
}
