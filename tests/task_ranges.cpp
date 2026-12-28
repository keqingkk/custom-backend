#include "task_ranges.h"

#include <array>
#include <cstdio>
#include <initializer_list>

using task_ranges::task_context;
using task_ranges::task_info;

using partition_fn = task_context (*)(const task_info &, int, int);

static bool check(const task_info & info, int workers, partition_fn partition) {
    std::array<int, 65> visits{};
    for (int id = 0; id < workers; ++id) {
        const auto t = partition(info, id, workers);
        if (t.begin < 0 || t.begin >= t.end || t.end > info.total_work || t.step <= 0 ||
            t.worker_id != id || t.num_workers != workers || t.begin % info.alignment != 0 ||
            (t.end != info.total_work && t.end % info.alignment != 0)) return false;
        const bool cyclic = partition == task_ranges::native && info.min_grain == 1 && info.alignment == 1;
        if (cyclic && (t.begin != id || t.end != info.total_work || t.step != workers)) return false;
        if (!cyclic && t.step != 1) return false;
        int units = 0;
        for (int64_t i = t.begin; i < t.end; i += t.step) {
            if (++visits[i] != 1) return false;
            ++units;
        }
        if (units < std::min(info.total_work, info.min_grain)) return false;
    }
    return std::count(visits.begin(), visits.end(), 1) == info.total_work;
}

int main() {
    for (int work = 1; work <= 65; ++work) {
        for (int grain : {1, 2, 3, 8, 17, 80}) {
            for (int alignment : {1, 2, 4, 7, 16, 128}) {
                for (int cap : {1, 3, 32}) {
                    const task_info info{work, grain, alignment, cap};
                    const int limit = task_ranges::worker_count(info, 8);
                    if (limit < 1 || limit > std::min(8, cap)) return 1;
                    if (grain == 1 && alignment == 1 && limit != std::min({work, cap, 8})) return 1;
                    for (int id = 0; id < 8; ++id) {
                        const auto t = task_ranges::partition(info, id, 8);
                        if (t.num_workers != limit || (t.begin == t.end) != (id >= limit)) return 1;
                    }
                    // GGML may start fewer workers than requested.
                    for (int n = 1; n <= limit; ++n) {
                        if (!check(info, n, task_ranges::native) || !check(info, n, task_ranges::contiguous)) {
                            std::fprintf(stderr, "work=%d grain=%d alignment=%d workers=%d\n", work, grain, alignment, n);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}
