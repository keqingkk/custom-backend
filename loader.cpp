#include "operator_api.h"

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

using init_fn = decltype(&custom_op_init_v1);

#ifdef _WIN32
using module_ptr = std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)>;
module_ptr open_module(const fs::path & path) {
    return module_ptr(LoadLibraryExW(path.c_str(), nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS), FreeLibrary);
}
init_fn get_init(const module_ptr & handle) {
    return reinterpret_cast<init_fn>(GetProcAddress(handle.get(), "custom_op_init_v1"));
}
#else
using module_ptr = std::unique_ptr<void, decltype(&dlclose)>;
module_ptr open_module(const fs::path & path) {
    return module_ptr(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL), dlclose);
}
init_fn get_init(const module_ptr & handle) {
    return reinterpret_cast<init_fn>(dlsym(handle.get(), "custom_op_init_v1"));
}
#endif

// Use this module's own location, even when llama-cli starts in another directory.
fs::path operator_directory() {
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
    return fs::path(path).parent_path() / "operators";
#else
    Dl_info info{};
    if (!dladdr(&anchor, &info) || !info.dli_fname) {
        return {};
    }
    return fs::absolute(info.dli_fname).parent_path() / "operators";
#endif
}

struct registry {
    std::array<const custom_op_v1 *, GGML_OP_COUNT> ops{};
    size_t count = 0;

    void load(const fs::path & path) {
        const auto filename = path.filename().u8string();
        auto handle = open_module(path);
        if (!handle) {
            std::fprintf(stderr, "CustomCPU: cannot load %s\n", filename.c_str());
            return;
        }
        auto init = get_init(handle);
        const auto * op = init ? init() : nullptr;
        if (!op || op->ggml_api_version != GGML_BACKEND_API_VERSION ||
            op->tensor_size != sizeof(ggml_tensor) || op->op <= GGML_OP_NONE ||
            op->op >= GGML_OP_COUNT || !op->supports || !op->compute) {
            std::fprintf(stderr, "CustomCPU: incompatible operator %s\n", filename.c_str());
            return;
        }
        if (ops[op->op]) {
            std::fprintf(stderr, "CustomCPU: skipping duplicate operator %s\n", filename.c_str());
            return;
        }
        // The registry holds pointers into the module for the process lifetime.
        // Do not call FreeLibrary from a DLL's static destructors on Windows.
        handle.release();
        ops[op->op] = op;
        ++count;
        std::fprintf(stderr, "CustomCPU: loaded %s\n", filename.c_str());
    }

    registry() {
        try {
            const auto dir = operator_directory();
            if (!dir.empty() && fs::is_directory(dir)) {
                std::vector<fs::path> paths;
                for (const auto & entry : fs::directory_iterator(dir)) {
                    if (entry.path().extension() == CUSTOM_OP_SUFFIX &&
                        !entry.is_symlink() && entry.is_regular_file()) {
                        paths.push_back(entry.path());
                    }
                }
                std::sort(paths.begin(), paths.end());
                for (const auto & path : paths) {
                    load(path);
                }
            }
        } catch (const std::exception & error) {
            std::fprintf(stderr, "CustomCPU: %s\n", error.what());
        }
        if (!count) {
            std::fprintf(stderr, "CustomCPU: no operators loaded, using native backends\n");
        }
    }
};

const registry & operators() {
    static const registry instance;
    return instance;
}
} // namespace

bool has_operators() {
    return operators().count > 0;
}

const custom_op_v1 * find_operator(const ggml_tensor * node) {
    const auto * op = operators().ops[node->op];
    return op && op->supports(node) ? op : nullptr;
}
