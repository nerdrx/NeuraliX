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
    std::vector<float> logits;           // reused across steps

    bool stopped = false;
    // M5.6: prefill phase signal + cancel check before any work.
    if (hook && !hook(RequestPhase::Prefill, 0,
                      static_cast<uint64_t>(cfg.max_new_tokens))) {
        res.finish = FinishReason::Aborted;
        if (result_out) *result_out = res;
        return true;
    }
    for (int step = 0; step < cfg.max_new_tokens && !stopped; ++step) {
        // Stateless executor: recompute the full prefix (O(n^2) baseline;
        // incremental KV/recurrent state is M6 work).
        logits.resize(seq.size() * vocab);
        if (!exec_.forward(seq.data(), static_cast<int>(seq.size()),
                           logits.data())) {
            return false;
        }

        // Next-token distribution = logits at the LAST position.
        const float* last = logits.data() + (seq.size() - 1) * vocab;

        SamplingParams sp = cfg.sampling;
        if (cfg.repeat_window > 0 && sp.repetition_penalty != 1.0f) {
            const size_t w = std::min(static_cast<size_t>(cfg.repeat_window),
                                      seq.size());
            sp.repeat_tokens.assign(seq.end() - static_cast<long>(w), seq.end());
        }

        const int32_t tok = sample_token(last, vocab, sp, rng);

        res.generated.push_back(tok);
        res.tokens.push_back(tok);
        seq.push_back(tok);
        res.forward_calls = step + 1;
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
    }

    if (result_out) *result_out = res;
    return true;
}

} // namespace neuralix::server