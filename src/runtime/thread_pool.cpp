#include "runtime/thread_pool.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace neuralix::runtime {

// Single-slot job design: the submitter publishes ONE current job; ALL
// workers see it (generation flip), pull chunks from it, and acknowledge.
// (The first version used a queue — only the worker that popped the job saw
// it, so `finished >= threads_` never fired. Deadlock. Single slot is also
// all we need: executors submit sequentially.)
struct ThreadPool::Impl {
    std::mutex mu;
    std::condition_variable cv_work;   // workers wake on publish / stop
    std::condition_variable cv_finish; // submitter waits for acknowledgment
    // Job slot: cur != nullptr while a job is in flight. done counts workers
    // that have finished pulling chunks for the CURRENT generation.
    void* cur = nullptr;
    uint64_t generation = 0;
    std::atomic<uint64_t> done{0};
    bool stop = false;
    std::vector<std::thread> workers;
};

// One parallel_for in flight at a time (executor submits sequentially).
struct Job {
    const std::function<void(uint64_t, uint64_t)>* fn;
    uint64_t begin, end, chunk;
    std::atomic<uint64_t> next{0};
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
    uint64_t seen_gen = 0;
    for (;;) {
        Job* job = nullptr;
        {
            std::unique_lock<std::mutex> lk(impl_->mu);
            impl_->cv_work.wait(lk, [this, &seen_gen] {
                return impl_->stop || impl_->generation != seen_gen;
            });
            if (impl_->stop) return;
            seen_gen = impl_->generation;
            job = static_cast<Job*>(impl_->cur);
        }
        if (!job) continue;
        // Pull chunks until exhausted; the submitter participates too.
        for (;;) {
            const uint64_t i = job->next.fetch_add(job->chunk, std::memory_order_relaxed);
            if (i >= job->end) break;
            const uint64_t e = std::min(i + job->chunk, job->end);
            (*job->fn)(i, e);
        }
        // Ack under impl_->mu: the submitter's cv_finish predicate reads
        // done while holding mu. Incrementing + notifying OUTSIDE the lock
        // loses the race "submitter checks 31<32 -> worker finishes ->
        // worker notifies -> submitter sleeps" = permanent deadlock (seen
        // live as the test_generator hang). With the increment under mu,
        // the submitter either sees it before sleeping or gets the notify.
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
            impl_->done.fetch_add(1, std::memory_order_release);
        }
        impl_->cv_finish.notify_all();
    }
}

void ThreadPool::parallel_for(uint64_t begin, uint64_t end, uint64_t grain,
                              const std::function<void(uint64_t, uint64_t)>& fn) {
    if (begin >= end) return;
    if (grain == 0) grain = 1;
    // Deterministic chunk size: depends only on range, pool size, grain.
    const uint64_t span = end - begin;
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
        impl_->cur = &job;
        impl_->done.store(0, std::memory_order_relaxed);
        ++impl_->generation; // flips every worker's predicate
    }
    impl_->cv_work.notify_all();

    // Submitter participates (helps short jobs; no idle-core waste).
    for (;;) {
        const uint64_t i = job.next.fetch_add(job.chunk, std::memory_order_relaxed);
        if (i >= job.end) break;
        const uint64_t e = std::min(i + job.chunk, job.end);
        fn(i, e);
    }
    // Wait for EVERY worker to acknowledge before the stack Job dies.
    {
        std::unique_lock<std::mutex> lk(impl_->mu);
        impl_->cv_finish.wait(lk, [&] {
            return impl_->done.load(std::memory_order_acquire) >= threads_;
        });
        impl_->cur = nullptr;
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