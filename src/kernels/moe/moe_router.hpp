#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

namespace neuralix::kernels {

// MoE router: softmax over expert logits -> top-K selection -> dispatch
// permutation -> weighted expert reduction.
//
// Ground truth (verified against real Qwen4 file): router weight
// blk.N.ffn_gate_inp.weight is F32 [hidden=2048, experts=256], row-major;
// top-8 routed experts per token + 1 shared expert handled separately.
//
// CPU-portable implementations (M3); the HIP versions share these exact
// semantics so dispatch order, tie-breaking, and weight renormalization
// are identical between reference and device paths.

// Softmax with max-subtraction (numerically stable). len logits -> len probs.
// Returns false on len == 0.
bool router_softmax(const float* logits, float* probs, size_t len);

// Top-K selection: given `len` expert scores for ONE token, select the K
// highest. Deterministic tie-breaking: lower expert index wins. Weights are
// the softmax probs of the selected experts, RENORMALIZED to sum to 1
// (matches llama.cpp's moe_router behavior of selecting from post-softmax
// probs and rescaling).
//
// Outputs (caller-sized):
//   sel_indices[K]  expert ids, in descending-score order
//   sel_weights[K]  renormalized weights
//   sel_probs[K]    pre-normalization softmax probs (diagnostics)
// Returns false if len < K.
bool router_top_k(const float* probs, size_t len, uint32_t k,
                  uint32_t* sel_indices, float* sel_weights, float* sel_probs);

// Dispatch permutation for a batch of T tokens each routed to K experts.
// Produces the token-permutation layout used to batch expert GEMMs:
//   expert_offsets[e]   .. expert_offsets[e+1] = range in permuted order
//   permuted_token[e_range] = original token index
//   permuted_slot       = which of the token's K experts this position is
// Counting sort by expert id: O(T*K + E), stable in (token, slot) order.
struct DispatchPlan {
    std::vector<uint32_t> expert_offsets;  // E+1 entries, expert_offsets[E] = T*K
    std::vector<uint32_t> permuted_token;  // T*K entries: original token idx
    std::vector<uint8_t> permuted_slot;    // T*K entries: slot within token
    uint32_t total_positions() const {
        return static_cast<uint32_t>(permuted_token.size());
    }
};

// Build dispatch plan from top-k results. tokens: T*K expert ids in
// token-major order (token t, slot s at index t*K+s).
DispatchPlan build_dispatch_plan(const uint32_t* expert_ids, uint32_t num_tokens,
                                 uint32_t num_experts);

// Weighted expert reduction: out[t*hidden + h] = sum_s w[t,s] * expert_out[pos, h]
// where pos enumerates token t's expert outputs in the PERMUTED layout.
// expert_out must be laid out per DispatchPlan (contiguous per expert).
// Returns false on dimension mismatch.
bool expert_weighted_reduce(const float* expert_out, const DispatchPlan& plan,
                            const float* sel_weights, uint32_t num_tokens,
                            uint32_t hidden, float* out);

} // namespace neuralix::kernels