#include "scheduler_api.h"

#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {
// The calling thread runs shard 0. Other workers sleep between dispatches.
struct thread_pool {
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable ready, done;
    bool stopping = false;
    uint64_t generation = 0;
    int nth = 0;
    int pending = 0;
    custom_compute_fn compute = nullptr;
    ggml_tensor * dst = nullptr;
    ggml_status result = GGML_STATUS_SUCCESS;

    void worker(int ith) {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            ready.wait(lock, [&] { return stopping || generation != seen; });
            if (stopping) return;
            seen = generation;
            if (ith >= nth) continue;

            // Dispatch cannot change the job until all participants finish.
            lock.unlock();
            const auto status = compute(dst, ith, nth);
            lock.lock();
            if (result == GGML_STATUS_SUCCESS) result = status;
            if (--pending == 0) done.notify_one();
        }
    }

    ~thread_pool() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto & t : workers) t.join();
    }
};

void * init(int n_threads) {
    try {
        auto pool = std::make_unique<thread_pool>();
        pool->workers.reserve(n_threads - 1);
        for (int i = 1; i < n_threads; ++i) {
            pool->workers.emplace_back(&thread_pool::worker, pool.get(), i);
        }
        return pool.release();
    } catch (...) {
        // Destruction also joins any workers created before a startup failure.
        return nullptr;
    }
}

ggml_status dispatch(void * state, custom_compute_fn compute, ggml_tensor * dst, int n_tasks) {
    if (n_tasks == 1) return compute(dst, 0, 1);
    auto & pool = *static_cast<thread_pool *>(state);
    std::unique_lock<std::mutex> lock(pool.mutex);
    pool.compute = compute;
    pool.dst = dst;
    pool.nth = n_tasks;
    pool.pending = n_tasks - 1;
    pool.result = GGML_STATUS_SUCCESS;
    ++pool.generation;
    lock.unlock();
    pool.ready.notify_all();

    const auto status = compute(dst, 0, n_tasks);
    lock.lock();
    pool.done.wait(lock, [&] { return pool.pending == 0; });
    pool.dst = nullptr;
    pool.compute = nullptr;
    return status == GGML_STATUS_SUCCESS ? pool.result : status;
}
} // namespace

extern "C" const custom_scheduler_v1 * custom_scheduler_init_v1() {
    static const custom_scheduler_v1 scheduler = {
        GGML_BACKEND_API_VERSION, sizeof(ggml_tensor), init, dispatch,
        [](void * state) { delete static_cast<thread_pool *>(state); },
    };
    return &scheduler;
}
