#pragma once

#include <algorithm>
#include <cstdint>

// Optional C++ helpers for independent work units. Not part of the plugin ABI.
namespace task_ranges {
struct task_info {
    int64_t total_work;
    int64_t min_grain;
    int64_t alignment;
    int max_parallelism;
};

struct task_context {
    int64_t begin;
    int64_t end;
    int64_t step;
    int worker_id;
    int num_workers;
};

inline bool valid(const task_info & info) {
    return info.total_work >= 0 && info.min_grain > 0 && info.alignment > 0 && info.max_parallelism > 0;
}

inline int worker_count(const task_info & info, int available) {
    if (info.total_work <= info.min_grain) return 1;
    // Reserve the last (possibly unaligned) task. Every preceding task needs
    // ceil(min_grain / alignment) whole blocks. Avoid rounding up by addition.
    const int64_t blocks_per_task = 1 + (info.min_grain - 1) / info.alignment;
    const int64_t blocks = (info.total_work - info.min_grain) / info.alignment;
    return static_cast<int>(std::min<int64_t>(std::min(available, info.max_parallelism),
                                              1 + blocks / blocks_per_task));
}

inline task_context contiguous(const task_info & info, int id, int workers) {
    const int64_t blocks = info.total_work / info.alignment;
    const int64_t per_worker = blocks / workers;
    const int64_t extra = blocks % workers;
    // Earlier workers take one extra block each. Only the final end can be unaligned.
    const auto boundary = [&](int i) {
        if (i == workers) return info.total_work;
        return (per_worker * i + std::min<int64_t>(i, extra)) * info.alignment;
    };
    return {boundary(id), boundary(id + 1), 1, id, workers};
}

inline task_context native(const task_info & info, int ith, int nth) {
    // Preserve the CPU kernel's cyclic row layout for independently addressable units.
    if (info.alignment == 1 && info.min_grain == 1) {
        return {ith, info.total_work, nth, ith, nth};
    }
    return contiguous(info, ith, nth);
}

// Every worker enters forward, even if only a subset has useful work.
inline task_context partition(const task_info & info, int ith, int nth) {
    if (!valid(info) || info.total_work == 0 || nth <= 0) return {0, 0, 1, ith, 0};
    const int active = worker_count(info, nth);
    if (ith < 0 || ith >= active) return {0, 0, 1, ith, active};
    return native(info, ith, active);
}
} // namespace task_ranges
