#include "kernels/moe/moe_router.hpp"
#include <cmath>
#include <algorithm>
#include <numeric>

namespace neuralix::kernels {

bool router_softmax(const float* logits, float* probs, size_t len) {
    if (len == 0) return false;
    
    // Max-subtraction for numerical stability
    float maxv = logits[0];
    for (size_t i = 1; i < len; ++i) maxv = std::max(maxv, logits[i]);
    
    double sum = 0.0;
    for (size_t i = 0; i < len; ++i) {
        const float e = std::exp(logits[i] - maxv);
        probs[i] = e;
        sum += e;
    }
    const float inv = static_cast<float>(1.0 / sum);
    for (size_t i = 0; i < len; ++i) probs[i] *= inv;
    return true;
}

bool router_top_k(const float* probs, size_t len, uint32_t k,
                  uint32_t* sel_indices, float* sel_weights, float* sel_probs) {
    if (len < k || k == 0) return false;
    
    // Selection sort for top-K: K is small (8), deterministic ties by lower
    // index first. O(len*K) is fine for len=256, K=8; the HIP path uses a
    // wave-parallel bitonic select with identical tie semantics.
    std::vector<char> selected(len, 0);
    double wsum = 0.0;
    for (uint32_t s = 0; s < k; ++s) {
        int best = -1;
        for (size_t i = 0; i < len; ++i) {
            if (selected[i]) continue;
            if (best < 0 || probs[i] > probs[best]) best = static_cast<int>(i);
            // strict '>' keeps the LOWER index on ties (probs[best] first)
        }
        selected[best] = 1;
        sel_indices[s] = static_cast<uint32_t>(best);
        sel_probs[s] = probs[best];
        wsum += probs[best];
    }
    
    // Renormalize selected weights to sum 1
    const float inv = (wsum > 0.0) ? static_cast<float>(1.0 / wsum) : 0.0f;
    for (uint32_t s = 0; s < k; ++s) sel_weights[s] = sel_probs[s] * inv;
    return true;
}

DispatchPlan build_dispatch_plan(const uint32_t* expert_ids, uint32_t num_tokens,
                                 uint32_t num_experts) {
    const uint32_t total = num_tokens * 8;  // K=8 routed experts per token
    
    DispatchPlan plan;
    plan.expert_offsets.assign(num_experts + 1, 0);
    plan.permuted_token.reserve(total);
    plan.permuted_slot.reserve(total);
    
    // Count pass
    for (uint32_t i = 0; i < total; ++i) {
        plan.expert_offsets[expert_ids[i] + 1]++;
    }
    // Prefix sum
    for (uint32_t e = 0; e < num_experts; ++e) {
        plan.expert_offsets[e + 1] += plan.expert_offsets[e];
    }
    // Stable fill: iterate tokens in order, slots in order; each position is
    // written at its expert's write cursor (NOT appended sequentially).
    plan.permuted_token.resize(total);
    plan.permuted_slot.resize(total);
    std::vector<uint32_t> write_pos(plan.expert_offsets.begin(),
                                    plan.expert_offsets.end() - 1);
    for (uint32_t t = 0; t < num_tokens; ++t) {
        for (uint32_t s = 0; s < 8; ++s) {
            const uint32_t e = expert_ids[t * 8 + s];
            const uint32_t pos = write_pos[e]++;
            plan.permuted_token[pos] = t;
            plan.permuted_slot[pos] = static_cast<uint8_t>(s);
        }
    }
    (void)plan.expert_offsets[num_experts];  // == total by construction
    return plan;
}

bool expert_weighted_reduce(const float* expert_out, const DispatchPlan& plan,
                            const float* sel_weights, uint32_t num_tokens,
                            uint32_t hidden, float* out) {
    if (plan.permuted_token.size() != static_cast<size_t>(num_tokens) * 8) {
        return false;
    }
    
    std::fill(out, out + static_cast<size_t>(num_tokens) * hidden, 0.0f);
    
    // Scatter expert outputs back with weights. Each permuted position holds
    // one expert's output row for one token; expert_out rows are in the
    // permuted (expert-major) order.
    for (size_t p = 0; p < plan.permuted_token.size(); ++p) {
        const uint32_t t = plan.permuted_token[p];
        const uint32_t slot = plan.permuted_slot[p];
        const float w = sel_weights[t * 8 + slot];
        const float* src = expert_out + p * hidden;
        float* dst = out + static_cast<size_t>(t) * hidden;
        for (uint32_t h = 0; h < hidden; ++h) dst[h] += w * src[h];
    }
    return true;
}

} // namespace neuralix::kernels