// M5.9 P0-b: thread pool unit tests — completion, coverage, determinism.
#include "runtime/thread_pool.hpp"
#include <atomic>
#include <vector>
#include <algorithm>
#include <functional>
#include <iostream>
#include "test_common.hpp"

using namespace neuralix::runtime;

void test_covers_every_index_once() {
    std::cout << "Test: pool covers [0,n) exactly once... ";
    const uint64_t n = 100003; // prime — catches off-by-one chunk math
    std::vector<std::atomic<uint64_t>> hits(n);
    for (auto& h : hits) h.store(0);
    pool().parallel_for(0, n, 64, [&](uint64_t b, uint64_t e) {
        for (uint64_t i = b; i < e; ++i) hits[i].fetch_add(1);
    });
    for (uint64_t i = 0; i < n; ++i) CHECK(hits[i].load() == 1);
    std::cout << "PASSED\n";
}

void test_repeated_calls_deterministic() {
    std::cout << "Test: pool results bitwise-stable across calls... ";
    // GEMV-like: each chunk computes disjoint outputs from a fixed input.
    // The task writes through an explicit out pointer so the sequential
    // reference and the parallel run CANNOT share a buffer (first version
    // of this test compared out1 against a never-written out2 — test bug).
    const int C = 2048, O = 65536;
    std::vector<float> x(C, 0.001f), w((size_t)C * O, 0.0f);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (float)((i * 2654435761u) % 1000) / 1000.0f - 0.5f;

    auto make_task = [&x, &w](float* out) {
        return [out, &x, &w, C, O](uint64_t b, uint64_t e) {
            for (uint64_t o = b; o < e; ++o) {
                float acc = 0.0f;
                for (int i = 0; i < C; ++i) acc += x[i] * w[(size_t)i * O + o];
                out[o] = acc;
            }
        };
    };

    std::vector<float> out_seq(O, 0.0f);
    // Sequential reference: identical per-o computation, any split.
    {
        auto t = make_task(out_seq.data());
        const uint64_t step = 4096;
        for (uint64_t b = 0; b < O; b += step) t(b, std::min(b + step, (uint64_t)O));
    }

    std::vector<float> out_par(O, 7.0f); // poison: must be fully overwritten
    pool().parallel_for(0, O, 32, make_task(out_par.data()));
    for (int i = 0; i < O; ++i) CHECK(out_par[i] == out_seq[i]); // BITWISE

    // Many rapid calls: no deadlock, no corruption.
    for (int r = 0; r < 50; ++r) pool().parallel_for(0, O, 32, make_task(out_par.data()));
    for (int i = 0; i < O; ++i) CHECK(out_par[i] == out_seq[i]);
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "\n=== ThreadPool Unit Tests (M5.9 P0-b) ===\n\n";
    try {
        test_covers_every_index_once();
        test_repeated_calls_deterministic();
        std::cout << "\n=== All tests PASSED ===\n\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTest FAILED with exception: " << e.what() << "\n\n";
        return 1;
    }
}