#include "runtime/thread_pool.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace neuralix::runtime {

struct ThreadPool::Impl {
    std::mutex mu;
    std::condition_variable cv_work;   // workers wake on new job / stop
    std::condition_variable cv_finish; // submitter waits for job completion
    std::queue<void*> jobs;            // Job* — owner (submitter) stack-allocates
    bool stop = false;
    std::vector<std::thread> workers;
};

// One parallel_for in flight per submitter; workers pull chunks atomically.
struct Job {
    const std::function<void(uint64_t, uint64_t)>* fn;
    uint64_t begin, end, chunk;
    std::atomic<uint64_t> next{0};
    std::atomic<uint32_t> finished{0};
};

ThreadPool::ThreadPool(uint32_t threads) : threads_(threads ? threads : 1), impl_(new Impl) {
    for (uint32_t i = 0; i < threads_; ++i) {
        impl_->workers.emplace_back([this] { run(); });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->stop = true;
    }
    impl_->cv_work.notify_all();
    for (auto& t : impl_->workers) t.join();
    delete impl_;
}

void ThreadPool::run() {
    for (;;) {
        Job* job = nullptr;
        {
            std::unique_lock<std::mutex> lk(impl_->mu);
            impl_->cv_work.wait(lk, [this] { return impl_->stop || !impl_->jobs.empty(); });
            if (impl_->stop) return;
            job = static_cast<Job*>(impl_->jobs.front());
            impl_->jobs.pop();
        }
        // Pull chunks until exhausted; the submitter participates too.
        for (;;) {
            const uint64_t i = job->next.fetch_add(job->chunk, std::memory_order_relaxed);
            if (i >= job->end) break;
            const uint64_t e = std::min(i + job->chunk, job->end);
            (*job->fn)(i, e);
        }
        job->finished.fetch_add(1, std::memory_order_release);
        impl_->cv_finish.notify_all();
    }
}

void ThreadPool::parallel_for(uint64_t begin, uint64_t end, uint64_t grain,
                              const std::function<void(uint64_t, uint64_t)>& fn) {
    if (begin >= end) return;
    if (grain == 0) grain = 1;
    // Deterministic chunk size: depends only on range, pool size, grain.
    uint64_t span = end - begin;
    uint64_t chunk = (span + threads_ * 4 - 1) / (threads_ * 4);
    chunk = ((chunk + grain - 1) / grain) * grain; // round up to grain multiple
    if (chunk == 0) chunk = grain;

    if (threads_ == 1) { // degenerate pool: run inline
        for (uint64_t i = begin; i < end; i += chunk) fn(i, std::min(i + chunk, end));
        return;
    }

    Job job{&fn, begin, end, chunk};
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->jobs.push(&job);
    }
    impl_->cv_work.notify_all();

    // Submitter participates (helps short jobs; no idle-core waste).
    for (;;) {
        const uint64_t i = job.next.fetch_add(job.chunk, std::memory_order_relaxed);
        if (i >= end) break;
        const uint64_t e = std::min(i + job.chunk, end);
        fn(i, e);
    }
    // Wait for every worker to have touched this job before the stack Job dies.
    {
        std::unique_lock<std::mutex> lk(impl_->mu);
        impl_->cv_finish.wait(lk, [&] { return job.finished.load(std::memory_order_acquire) >= threads_; });
    }
}

ThreadPool& pool() {
    static ThreadPool instance([] {
        uint32_t n = std::thread::hardware_concurrency();
        if (n == 0) n = 4;
        return n > 64 ? 64u : n;
    }());
    return instance;
}

} // namespace neuralix::runtime