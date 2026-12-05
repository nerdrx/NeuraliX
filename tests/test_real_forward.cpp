// Env-gated smoke test: run the graph executor on REAL dequantized weights.
// Skips when NEURALIX_TEST_GGUF is unset.
//
// This validates the full chain: GGUF parse -> dequant -> WeightProvider ->
// GraphExecutor -> logits. Shape contract check: the executor's matmuls must
// produce finite, non-degenerate logits on real weights.
#include "test_common.hpp"
#include "runtime/gguf_weight_provider.hpp"
#include "runtime/graph_executor.hpp"
#include <cstdlib>
#include <iostream>
#include <vector>
#include <cmath>

using namespace neuralix::runtime;

int main() {
    std::cout << "Test: real-weight forward smoke... ";

    const char* path = std::getenv("NEURALIX_TEST_GGUF");
    if (!path || !*path) {
        std::cout << "SKIPPED (NEURALIX_TEST_GGUF unset)\n";
        return 0;
    }

    try {
        auto weights = GGUFWeightProvider::open(path, 8ull << 30);
        GGUFWeightProvider* weights_raw = weights.get(); // stats after move

        // Build the plan from the real inventory.
        std::vector<TensorSpec> inventory;
        {
            // Read tensor info from the underlying file via a friend-ish accessor.
            // (GGUFWeightProvider exposes the file through a public method for tests.)
            const auto& file = weights->file();
            inventory.reserve(file.tensors.size());
            for (const auto& info : file.tensors) {
                TensorSpec spec;
                spec.name = info.name;
                spec.dims.assign(info.dimensions.begin(), info.dimensions.end());
                inventory.push_back(std::move(spec));
            }
        }
        auto plan = build_plan(inventory);
        CHECK(plan.valid());

        std::shared_ptr<const WeightProvider> wp = std::move(weights);
        GraphExecutor exec(plan, wp);

        // Single-token forward on a few token IDs.
        const int32_t tokens[] = {1, 200, 5000};
        std::vector<float> logits(plan.vocab, 0.0f);
        bool ok = exec.forward(tokens, 1, logits.data());
        CHECK(ok);

        // Logits must be finite and non-degenerate.
        double maxabs = 0.0;
        bool all_finite = true;
        for (float x : logits) {
            if (!std::isfinite(x)) { all_finite = false; break; }
            maxabs = std::max(maxabs, (double)std::abs(x));
        }
        CHECK(all_finite);
        CHECK(maxabs > 1e-6); // not all zeros

        std::cout << "PASSED (maxabs_logit=" << maxabs
                  << " hits=" << weights_raw->cache_hits()
                  << " misses=" << weights_raw->cache_misses() << ")\n";
    } catch (const std::exception& e) {
        std::cout << "FAILED: " << e.what() << "\n";
        return 1;
    }
    return 0;
}