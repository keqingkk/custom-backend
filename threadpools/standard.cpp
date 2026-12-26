#include "threadpool_api.h"

#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace {
// Simple reference implementation. The caller is worker 0. All other
// workers persist across graphs, including graphs with a smaller team.
class standard_pool {
    std::mutex mutex;
    std::condition_variable ready;
    std::condition_variable done;
    std::vector<std::thread> threads;
    bool stopping = false;
    uint64_t generation = 0;
    int active = 0;
    int pending = 0;
    custom_team_worker worker = nullptr;
    void * data = nullptr;

    void loop(int id) {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            ready.wait(lock, [&] { return stopping || seen != generation; });
            if (stopping) return;
            seen = generation;
            if (id >= active) continue;
            const auto fn = worker;
            void * arg = data;
            lock.unlock();
            fn(arg, id);
            lock.lock();
            if (--pending == 0) done.notify_one();
        }
    }

public:
    bool start(int capacity) {
        if (capacity < 1) return false;
        threads.reserve(capacity - 1);
        for (int i = 1; i < capacity; ++i) threads.emplace_back(&standard_pool::loop, this, i);
        return true;
    }

    bool run(int nth, custom_team_worker fn, void * arg) {
        if (!fn || nth < 1 || size_t(nth - 1) > threads.size()) return false;
        if (nth == 1) {
            fn(arg, 0);
            return true;
        }
        std::unique_lock<std::mutex> lock(mutex);
        active = nth;
        pending = nth - 1;
        worker = fn;
        data = arg;
        ++generation;
        lock.unlock();
        ready.notify_all();
        fn(arg, 0);
        lock.lock();
        done.wait(lock, [&] { return pending == 0; });
        worker = nullptr;
        data = nullptr;
        return true;
    }

    ~standard_pool() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto & thread : threads) thread.join();
    }
};

void * create(int capacity) {
    standard_pool * pool = nullptr;
    try {
        pool = new standard_pool;
        if (pool->start(capacity)) return pool;
    } catch (...) {
        // A partial team cannot enter GGML barriers. Stop all started workers.
    }
    delete pool;
    return nullptr;
}
} // namespace

extern "C" const custom_threadpool * custom_threadpool_init() {
    static const custom_threadpool api = {
        CUSTOM_THREADPOOL_ABI_VERSION, sizeof(custom_threadpool), create,
        [](void * ctx, int nth, custom_team_worker fn, void * arg) {
            return static_cast<standard_pool *>(ctx)->run(nth, fn, arg);
        },
        [](void * ctx) { delete static_cast<standard_pool *>(ctx); },
    };
    return &api;
}
