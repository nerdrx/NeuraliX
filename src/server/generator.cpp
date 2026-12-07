#include "server/generator.hpp"

#include <algorithm>
#include <random>

namespace neuralix::server {

Generator::Generator(const runtime::ModelPlan& plan,
                     std::shared_ptr<const runtime::WeightProvider> weights)
    : plan_(plan), weights_(std::move(weights)), exec_(plan, weights_) {}

bool Generator::generate(const std::vector<int32_t>& prompt,
                         const GenerationConfig& cfg,
                         const std::function<void(int32_t)>& on_token,
                         GenerationResult* result_out,
                         const ProgressHook& hook) const {
    if (prompt.empty() || cfg.max_new_tokens <= 0) return false;

    const size_t vocab = static_cast<size_t>(plan_.vocab);

    // Validate token ids before the executor gathers from token_embd.
    for (int32_t t : prompt) {
        if (t < 0 || static_cast<size_t>(t) >= vocab) return false;
    }

    GenerationResult res;
    res.prompt = prompt;
    res.tokens = prompt; // contract: tokens == prompt + generated
    res.finish = FinishReason::MaxTokens;

    std::vector<int32_t> seq = prompt;
    std::mt19937 rng(cfg.sampling.seed); // per-call: no state leaks between runs

    bool stopped = false;
    // M5.6: prefill phase signal + cancel check before any work.
    if (hook && !hook(RequestPhase::Prefill, 0,
                      static_cast<uint64_t>(cfg.max_new_tokens))) {
        res.finish = FinishReason::Aborted;
        if (result_out) *result_out = res;
        return true;
    }

    // M6.4: prefill ONCE (builds the DecodeCache + first-position logits),
    // then O(1) decode_cached per token. Replaces the old O(n^2)
    // full-prefix recompute; per-step logits match the reference within
    // 1-2 ULP (see tests/test_kv_cache.cpp).
    std::vector<float> logits(vocab);
    runtime::DecodeCache cache;
    if (!exec_.prefill(prompt.data(), static_cast<int>(prompt.size()),
                       logits.data(), cache)) {
        return false;
    }
    res.forward_calls = 1;

    for (int step = 0; step < cfg.max_new_tokens && !stopped; ++step) {
        // Sample from the logits of the position AFTER the last emitted
        // token (prefill produced position |prompt|-1; each decode_cached
        // advances one position).
        SamplingParams sp = cfg.sampling;
        if (cfg.repeat_window > 0 && sp.repetition_penalty != 1.0f) {
            const size_t w = std::min(static_cast<size_t>(cfg.repeat_window),
                                      seq.size());
            sp.repeat_tokens.assign(seq.end() - static_cast<long>(w), seq.end());
        }

        const int32_t tok = sample_token(logits.data(), vocab, sp, rng);

        res.generated.push_back(tok);
        res.tokens.push_back(tok);
        seq.push_back(tok);
        res.forward_calls = step + 1; // prefill + step decodes so far
        if (on_token) on_token(tok);

        // M5.6: decode progress + cancel check at the token boundary.
        if (hook && !hook(RequestPhase::Decode,
                          static_cast<uint64_t>(res.generated.size()),
                          static_cast<uint64_t>(cfg.max_new_tokens))) {
            res.finish = FinishReason::Aborted;
            stopped = true;
            break;
        }

        for (int32_t s : cfg.stop_tokens) {
            if (tok == s) {
                res.finish = FinishReason::StopToken;
                stopped = true;
                break;
            }
        }

        // Advance the cache for the NEXT step — but ONLY when another step
        // will actually run. The old unconditional call burned a full
        // model pass (~62 s on the real model) after the LAST generated
        // token, purely wasted.
        if (!stopped && step + 1 < cfg.max_new_tokens) {
            if (!exec_.decode_cached(tok, cache, logits.data())) {
                return false;
            }
        }
    }

    if (result_out) *result_out = res;
    return true;
}

} // namespace neuralix::server