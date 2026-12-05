#include "server/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace neuralix::server {

int32_t sample_token(const float* logits, size_t vocab,
                     const SamplingParams& params, std::mt19937& rng) {
    if (vocab == 0) {
        throw std::invalid_argument("sample_token: vocab == 0");
    }

    // Working copy — never mutate the caller's logits.
    std::vector<float> work(vocab);
    std::memcpy(work.data(), logits, vocab * sizeof(float));

    // 1. Repetition penalty (llama.cpp convention: divide positive logits,
    //    multiply negative ones, so repeated tokens are pushed down).
    if (params.repetition_penalty != 1.0f && !params.repeat_tokens.empty()) {
        for (int32_t tok : params.repeat_tokens) {
            if (tok >= 0 && static_cast<size_t>(tok) < vocab) {
                float& l = work[static_cast<size_t>(tok)];
                if (l > 0.0f) l /= params.repetition_penalty;
                else l *= params.repetition_penalty;
            }
        }
    }

    // 2. Greedy short-circuit: temperature <= 0 or top_k == 1.
    const bool greedy = (params.temperature <= 0.0f) || (params.top_k == 1);
    if (!greedy && params.temperature > 0.0f) {
        const float inv_t = 1.0f / params.temperature;
        for (float& l : work) l *= inv_t;
    }
    if (greedy) {
        size_t best = 0;
        for (size_t i = 1; i < vocab; ++i) {
            if (work[i] > work[best]) best = i;
        }
        return static_cast<int32_t>(best);
    }

    // 3. Softmax -> probabilities (double accumulation for stability).
    float max_logit = work[0];
    for (float l : work) max_logit = std::max(max_logit, l);
    std::vector<double> probs(vocab, 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < vocab; ++i) {
        probs[i] = std::exp(static_cast<double>(work[i] - max_logit));
        sum += probs[i];
    }
    if (sum <= 0.0 || !std::isfinite(sum)) {
        // Degenerate distribution — fall back to argmax.
        size_t best = 0;
        for (size_t i = 1; i < vocab; ++i) {
            if (work[i] > work[best]) best = i;
        }
        return static_cast<int32_t>(best);
    }
    for (double& p : probs) p /= sum;

    // 4. min-p filter: drop tokens below min_p * max_prob.
    if (params.min_p > 0.0f) {
        double max_prob = *std::max_element(probs.begin(), probs.end());
        const double threshold = static_cast<double>(params.min_p) * max_prob;
        for (double& p : probs) {
            if (p < threshold) p = 0.0;
        }
    }

    // 5. top-k filter: keep only the k highest probabilities.
    if (params.top_k > 0 && static_cast<size_t>(params.top_k) < vocab) {
        std::vector<double> sorted = probs;
        std::nth_element(sorted.begin(), sorted.begin() + (params.top_k - 1),
                         sorted.end(), std::greater<double>());
        const double kth = sorted[static_cast<size_t>(params.top_k - 1)];
        for (double& p : probs) {
            if (p < kth) p = 0.0;
        }
    }

    // 6. top-p nucleus filter: keep the smallest set with cumsum >= top_p.
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        std::vector<size_t> idx(vocab);
        for (size_t i = 0; i < vocab; ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(),
                  [&](size_t a, size_t b) { return probs[a] > probs[b]; });
        double cumsum = 0.0;
        size_t cutoff = vocab;
        for (size_t i = 0; i < vocab; ++i) {
            cumsum += probs[idx[i]];
            if (cumsum >= static_cast<double>(params.top_p)) {
                cutoff = i + 1;
                break;
            }
        }
        std::vector<char> keep(vocab, 0);
        for (size_t i = 0; i < cutoff; ++i) keep[idx[i]] = 1;
        for (size_t i = 0; i < vocab; ++i) {
            if (!keep[i]) probs[i] = 0.0;
        }
    }

    // 7. Renormalize and sample.
    double total = 0.0;
    for (double p : probs) total += p;
    if (total <= 0.0) {
        // Everything filtered out — argmax fallback.
        size_t best = 0;
        for (size_t i = 1; i < vocab; ++i) {
            if (work[i] > work[best]) best = i;
        }
        return static_cast<int32_t>(best);
    }
    for (double& p : probs) p /= total;

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < vocab; ++i) {
        acc += probs[i];
        if (r < acc) return static_cast<int32_t>(i);
    }
    return static_cast<int32_t>(vocab - 1); // float-edge fallback
}

int32_t greedy_token(const float* logits, size_t vocab) {
    SamplingParams p; // defaults: temperature 0, no filters
    std::mt19937 rng(p.seed);
    return sample_token(logits, vocab, p, rng);
}

} // namespace neuralix::server