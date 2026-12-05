#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace neuralix::server {

// Sampling parameters for next-token selection. Mirrors the common
// OpenAI/llama.cpp knob set. All filters are disabled by default, so the
// zero-value struct is greedy decoding.
struct SamplingParams {
    // Temperature: logits are divided by this before sampling. <= 0 (or
    // exactly 0) means greedy (argmax). Typical values 0.7-1.0.
    float temperature = 0.0f;

    // top-k: keep only the k highest-probability tokens. 0 disables.
    int top_k = 0;

    // top-p (nucleus): keep the smallest token set whose cumulative
    // probability >= top_p. 1.0 disables.
    float top_p = 1.0f;

    // min-p: drop tokens whose probability < min_p * (max probability).
    // 0.0 disables. A robust alternative to top-k for open-ended text.
    float min_p = 0.0f;

    // Repetition penalty: divide the logits of tokens seen in the context
    // window by this (or multiply if < 1). 1.0 disables. Applied before
    // temperature. `repeat_tokens` supplies the window.
    float repetition_penalty = 1.0f;
    std::vector<int32_t> repeat_tokens;

    // RNG seed for reproducible sampling. Ignored when greedy.
    uint32_t seed = 1234;
};

// Select the next token id from a logits vector [vocab].
//
// Pipeline (documented order, applied in this sequence):
//   1. repetition penalty (if enabled)
//   2. temperature scaling (if > 0)
//   3. greedy short-circuit (temperature <= 0 OR top_k == 1) -> argmax
//   4. min-p filter (probability-based)
//   5. top-k filter
//   6. top-p nucleus filter
//   7. sample from the renormalized distribution using `rng`
//
// `rng` is supplied by the caller so a whole generation is reproducible
// from a single seed; this function does not reseed. Returns a token id in
// [0, vocab). Throws std::invalid_argument if vocab == 0.
//
// Determinism: for a fixed rng state and identical inputs the result is
// bitwise reproducible. Greedy paths never touch the rng.
int32_t sample_token(const float* logits, size_t vocab,
                     const SamplingParams& params, std::mt19937& rng);

// Convenience: run a full greedy decode from a logits vector (temperature 0,
// no filters). Useful for tests and deterministic baselines.
int32_t greedy_token(const float* logits, size_t vocab);

} // namespace neuralix::server