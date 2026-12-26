#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CUSTOM_THREADPOOL_ABI_VERSION 1u

// Each call runs one worker's entire subgraph. The worker may block at barriers.
typedef void (*custom_team_worker)(void * data, int ith);

// Run all IDs [0, nth) concurrently, exactly once each. Join every callback
// before returning. Failure to launch must be reported BEFORE starting any ID.
typedef bool (*custom_run_team)(void * pool, int nth, custom_team_worker worker, void * data);

struct custom_threadpool {
    uint32_t abi_version;
    size_t struct_size;
    // Each instance handles one team at a time, with 1 <= nth <= capacity.
    void * (*create)(int capacity);
    custom_run_team run_team;
    void (*destroy)(void * pool);
};

#if defined(_WIN32) && defined(CUSTOM_THREADPOOL_BUILD)
__declspec(dllexport)
#elif defined(__GNUC__) && !defined(_WIN32)
__attribute__((visibility("default")))
#endif
const struct custom_threadpool * custom_threadpool_init(void);

#ifdef __cplusplus
}
#endif
