#pragma once

#include "runtime/graph_executor.hpp"
#include "server/sampler.hpp"
#include "server/status.hpp" // ProgressHook (M5.6)

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace neuralix::server {

// Autoregressive text generation on top of the CPU GraphExecutor.
//
// STATE MODEL: M6.4 — generate() prefills ONCE (GraphExecutor::prefill
// builds a DecodeCache: causal k/v pools for the attention blocks + conv1d
// sliding windows for the DeltaNet blocks), then appends each sampled
// token with O(1) decode_cached(). Per-step logits match the stateless
// full-recompute reference within 1-2 ULP (tests/test_kv_cache.cpp). The
// control flow (stop conditions, sampling, streaming callback) is
// unchanged from the old O(n^2) loop.
struct GenerationConfig {
    int max_new_tokens = 64;

    // Generation halts when any of these token ids is sampled.
    // Typically {vocab.eos_id}. Checked AFTER the token is emitted, so the
    // stop token itself appears in `generated` (matching OpenAI semantics
    // where finish_reason=stop and the token is included).
    std::vector<int32_t> stop_tokens;

    // Sampling knobs. Greedy by default (temperature 0).
    SamplingParams sampling;

    // Repetition-penalty window: how many recent tokens feed
    // sampling.repeat_tokens (0 disables even if penalty != 1).
    int repeat_window = 64;

    // M5.6: per-request cancel token (from GenerationBackend::
    // reserve_cancel_token). The generator's ProgressHook aborts only when
    // THIS token is cancelled — concurrent requests are unaffected.
    // 0 = no cancellation scope.
    uint64_t cancel_token = 0;

    // M5.8 observability (ignored by the generator; read by backends that
    // log request history): task label ("chat"/"completion") and caller
    // identity (HttpRequest::peer).
    std::string task;
    std::string source;
};

enum class FinishReason : uint8_t {
    MaxTokens = 0, // hit max_new_tokens
    StopToken = 1, // a stop token was sampled
    Aborted = 2,   // progress hook returned false (client cancel, M5.6)
};

struct GenerationResult {
    std::vector<int32_t> prompt;     // copy of the input prompt
    std::vector<int32_t> generated;  // newly generated tokens only
    std::vector<int32_t> tokens;     // prompt + generated
    FinishReason finish = FinishReason::MaxTokens;
    int forward_calls = 0;           // executor invocations (== generated.size()+1 at most)
};

class Generator {
public:
    Generator(const runtime::ModelPlan& plan,
              std::shared_ptr<const runtime::WeightProvider> weights);

    // Generate from a token-id prompt. `on_token`, if set, is invoked once
    // per generated token (including a stop token) as it is produced —
    // the hook the SSE server streams through.
    //
    // Determinism: identical (prompt, config) yields identical output;
    // the sampler RNG is seeded per call from sampling.seed and never
    // leaks between calls.
    //
    // `hook` (optional, M5.6 dashboard): fired with Prefill before the
    // first forward and with Decode after each sampled token, carrying
    // (phase, tokens_done, tokens_total). If the hook returns false,
    // generation stops early and finish=Aborted (client-cancel path).
    //
    // Returns false only on executor failure (bad tokens / missing weights);
    // stop conditions are normal results, not errors.
    bool generate(const std::vector<int32_t>& prompt,
                  const GenerationConfig& cfg,
                  const std::function<void(int32_t)>& on_token = nullptr,
                  GenerationResult* result_out = nullptr,
                  const ProgressHook& hook = nullptr) const;

    const runtime::ModelPlan& plan() const { return plan_; }

    // M6.2: attach a GPU GEMV backend to the internal executor (null =
    // detach). Caller-owned; must outlive the Generator.
    void set_gemv_backend(runtime::GemvBackend* b) const {
        exec_.set_gemv_backend(b);
    }

private:
    runtime::ModelPlan plan_;
    std::shared_ptr<const runtime::WeightProvider> weights_;
    mutable runtime::GraphExecutor exec_;
};

} // namespace neuralix::server