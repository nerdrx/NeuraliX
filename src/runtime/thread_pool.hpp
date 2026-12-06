// Minimal fixed-size worker pool for the CPU executor (M5.9 P0-b).
//
// WHY: forwards were single-threaded scalar loops over ~33 GB of weights on
// a 32-core Zen 5. llama.cpp serves this model at ~10 s TTFT because its
// matvecs are all-core; ours weren't.
//
// DETERMINISM CONTRACT: parallel_for splits a range into CONTIGUOUS static
// chunks and every task writes a DISJOINT slice of the output. No shared
// accumulators, no reduction reordering -> bitwise-identical results to the
// sequential loop (the determinism test enforces this). Callers MUST only
// parallelize loops whose iterations are independent writes.
//
// Thread count is fixed at first use (pool() singleton). Tasks submitted
// while a parallel_for is running on another thread queue up and run later —
// the serving path is one executor thread at a time today, so this stays
// simple; the M6 GPU path replaces all of this anyway.
#pragma once

#include <cstdint>
#include <functional>

namespace neuralix::runtime {

class ThreadPool {
public:
    explicit ThreadPool(uint32_t threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Process indices [begin, end) with grain granularity: chunk = ceil to
    // multiple of grain so tasks stay cache-line friendly and the split is
    // deterministic for a given (begin,end,grain,thread-count).
    // `fn(chunk_begin, chunk_end)` MUST write disjoint outputs.
    void parallel_for(uint64_t begin, uint64_t end, uint64_t grain,
                      const std::function<void(uint64_t, uint64_t)>& fn);

    uint32_t size() const { return threads_; }

private:
    void run();
    uint32_t threads_;
    struct Impl;
    Impl* impl_;
};

// Lazy singleton: hardware_concurrency, clamped to [1, 64].
ThreadPool& pool();

} // namespace neuralix::runtime