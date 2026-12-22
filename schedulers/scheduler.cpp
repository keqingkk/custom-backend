#include "scheduler_api.h"
#include "task_ranges.h"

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
    int active = 0;
    task_info info{};
    int pending = 0;
    custom_compute_fn compute = nullptr;
    ggml_tensor * dst = nullptr;
    ggml_status result = GGML_STATUS_SUCCESS;

    ggml_status run(int id) const {
        const auto task = task_ranges::contiguous(info, id, active);
        return compute(dst, &task);
    }

    void worker(int id) {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            ready.wait(lock, [&] { return stopping || generation != seen; });
            if (stopping) return;
            seen = generation;
            if (id >= active) continue;

            // Dispatch cannot change the job until all participants finish.
            lock.unlock();
            const auto status = run(id);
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

ggml_status dispatch(void * state, custom_compute_fn compute, ggml_tensor * dst, const task_info * info) {
    auto & pool = *static_cast<thread_pool *>(state);
    const int active = task_ranges::worker_count(*info, static_cast<int>(pool.workers.size()) + 1);
    if (active == 1) {
        const auto task = task_ranges::contiguous(*info, 0, 1);
        return compute(dst, &task);
    }
    std::unique_lock<std::mutex> lock(pool.mutex);
    pool.compute = compute;
    pool.dst = dst;
    pool.info = *info;
    pool.active = active;
    pool.pending = active - 1;
    pool.result = GGML_STATUS_SUCCESS;
    ++pool.generation;
    lock.unlock();
    pool.ready.notify_all();

    const auto status = pool.run(0);
    lock.lock();
    pool.done.wait(lock, [&] { return pool.pending == 0; });
    pool.dst = nullptr;
    pool.compute = nullptr;
    return status == GGML_STATUS_SUCCESS ? pool.result : status;
}
} // namespace

extern "C" const custom_scheduler * custom_scheduler_init() {
    static const custom_scheduler scheduler = {
        GGML_BACKEND_API_VERSION, sizeof(ggml_tensor), init, dispatch,
        [](void * state) { delete static_cast<thread_pool *>(state); },
    };
    return &scheduler;
}
