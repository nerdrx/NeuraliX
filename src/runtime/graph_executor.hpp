#pragma once

#include <cstddef>
#include <span>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/model_plan.hpp"
#include "runtime/thread_pool.hpp"

namespace neuralix::runtime {

struct HCParams; // fwd decl

// WeightProvider: abstracts tensor retrieval for the graph executor.
// All tensors are expected as FP32, row-major [rows, cols], unless noted.
// Rows are the OUTPUT dimension (matmul: W^T * x -> out).
//
// Naming convention matches the real Qwen4 GGUF files:
//   blk.N.hc_attn_norm.weight     [hc_dim]
//   blk.N.hc_attn_down_inject     [hc_dim, low_rank + hc]  (combined rows)
//   blk.N.hc_attn_up.weight       [low_rank, hc_dim]
//   blk.N.ssm_norm.weight         [h_v]
//   blk.N.ssm_a                   [h_v]
//   blk.N.ssm_dt.bias             [h_v]
//   blk.N.attn_qkv_gate.weight    [n_embd, 2048 * h_v * S]  (Q, K, V fused)
//   ... etc.
//
// The executor calls get_tensor(name) -> float* (const), row-major.
// Throws std::runtime_error on missing tensor (no silent zeros).

// M6.2: compute-backend hook. The executor routes selected GEMVs through a
// backend when one is attached (GPU build line supplies it; the plain CPU
// build leaves it null and keeps today's behavior bit-for-bit). The
// interface is deliberately GEMV-only: M6.2 offloads single-token GEMVs
// (decode path); batched/fused kernels arrive with M6.3.
//
// CONTRACT: backends must be safe to call concurrently with other backend
// calls (the executor itself is single-threaded, but the serving path may
// attach a shared backend). Implementations own their device memory.
class GemvBackend {
public:
    virtual ~GemvBackend() = default;
    // out[o] = scale * sum_k x[k] * W[k*C + o]; W row-major [K, C].
    // Synchronous: returns only after `out` is fully written (host-visible).
    // Returns false on any failure (null pointers, shape, device error);
    // callers MUST fall back to the CPU path on false.
    virtual bool gemv(const float* x, const float* W, int K, int C,
                      float* out, int n_out, float scale) = 0;
    // Stats for /metrics + diagnostics (defaults keep simple backends trivial).
    virtual size_t cache_hits() const { return 0; }
    virtual size_t cache_misses() const { return 0; }

    // ------------------------------------------------------------------
    // M6.3: fused MoE expert FFN hook (single token). Backends that can run
    // the FFN directly on the NATIVE interleaved quantized expert tensors
    // override this; the default false keeps the CPU expert-plane path.
    //
    // LAYOUT CONTRACT: gate_q/up_q are IQ4_XS stacks [n_embd, ffn, E] with
    // one 256-weight block per (i,f) position (block p = i*ffn+f; the 256
    // dequantized floats are expert weights 0..E-1 — verified on the real
    // 33 GB GGUF, E == QK_K == 256). down_q is Q4_K [ffn, n_embd, E] with
    // block p = f*n_embd+o. See kernels/gpu/hip_moe.hpp.
    //
    // out is written (not accumulated) by backends; false on any failure
    // means "run the CPU path instead for this token".
    // ------------------------------------------------------------------
    struct MoeFfnInput {
        const float* x;         // [n_embd] one token, FP32 host
        const uint8_t* gate_q;  // IQ4_XS blocks, 136 B each
        const uint8_t* up_q;    // IQ4_XS blocks
        const uint8_t* down_q;  // Q4_K blocks, 144 B each
        const int* sel_experts; // [K] selected expert ids
        const float* sel_w;     // [K] renormalized router weights
        int n_embd;
        int ffn;
        int K;
        float* out;             // [n_embd] host, written
    };
    virtual bool moe_ffn(const MoeFfnInput& in) { (void)in; return false; }
};

class WeightProvider {
public:
    virtual ~WeightProvider() = default;

    // M6.3: raw (quantized, zero-copy) access to a tensor's file bytes, for
    // backends that consume native quant layouts (MoE expert stacks).
    // Empty span = unsupported (caller falls back to the FP32 path).
    virtual std::span<const uint8_t> get_tensor_raw(const std::string& name) const {
        (void)name;
        return {};
    }

    // Retrieve a tensor as FP32, row-major [rows, cols].
    // The pointer is owned by the provider; the executor does not delete it.
    virtual const float* get_tensor(const std::string& name, size_t& rows, size_t& cols) const = 0;

    // M6.5: PREFETCH hook — dequantize/fill `name` into the provider cache
    // WITHOUT returning a pointer (fire-and-forget warmup). Providers with
    // a parallel dequant path override this to spread the work across the
    // runtime pool; the default just calls get_tensor (correct, serial).
    // The executor uses it to warm a whole block's weights in parallel
    // BEFORE the token loop — serial big-tensor dequant was ~20 s/token of
    // prefill (measured: 1075 s for a 54-token prompt).
    virtual void prefetch_tensor(const std::string& name) const {
        size_t r = 0, c = 0;
        (void)get_tensor(name, r, c);
    }

    // M5.9 P0-a: retrieve ONE expert plane of a stacked [d0, d1, d2] tensor
    // (e.g. ffn_gate_exps [n_embd, expert_ffn, n_experts]) as contiguous
    // FP32 [d0*d1]. Providers that can dequantize a single plane straight
    // from the quantized file override this; the default dequantizes the
    // FULL tensor and copies the strided plane out (correct, slow — the
    // pre-P0-a behavior). The pointer is owned by the provider and valid
    // until the next call on that provider.
    virtual const float* get_expert_plane(const std::string& name, int expert,
                                          size_t& rows, size_t& cols) const {
        size_t full_r = 0, full_c = 0;
        const float* full = get_tensor(name, full_r, full_c);
        // 3-D stacks are served flattened as [d0*d1, d2] (see
        // quant_cache::tensor_shape): element (i,f,e) at (i*d1+f)*d2+e.
        if (full_c <= 1) throw std::runtime_error("get_expert_plane: not a stack: " + name);
        if (expert < 0 || static_cast<size_t>(expert) >= full_c) {
            throw std::runtime_error("get_expert_plane: expert " + std::to_string(expert) +
                                     " out of range [0," + std::to_string(full_c) + ") for " + name);
        }
        const size_t plane_elems = full_r; // d0*d1
        scratch_.resize(plane_elems);
        for (size_t k = 0; k < plane_elems; ++k) {
            scratch_[k] = full[k * full_c + static_cast<size_t>(expert)];
        }
        rows = plane_elems;
        cols = 1;
        return scratch_.data();
    }

    // M5.9 P0-a4: grouped multi-expert fetch. Default copies each expert's
    // plane out of the full tensor into its OWN slot of scratch_ (all slots
    // valid until the next grouped call — unlike the single-plane default,
    // which overwrites scratch_ every call). Cache-backed providers override
    // with ONE grouped decode pass over the quant blocks.
    virtual std::vector<const float*> get_expert_planes(
            const std::string& name, const std::vector<int>& experts) const {
        std::vector<const float*> out;
        out.reserve(experts.size());
        if (experts.empty()) return out;
        size_t full_r = 0, full_c = 0;
        const float* full = get_tensor(name, full_r, full_c);
        if (full_c <= 1) throw std::runtime_error("get_expert_planes: not a stack: " + name);
        for (int e : experts) {
            if (e < 0 || static_cast<size_t>(e) >= full_c) {
                throw std::runtime_error("get_expert_planes: expert " + std::to_string(e) +
                                         " out of range [0," + std::to_string(full_c) + ") for " + name);
            }
        }
        scratch_.assign(full_r * experts.size(), 0.0f); // full_r = d0*d1 = plane elems
        for (size_t s = 0; s < experts.size(); ++s) {
            float* dst = scratch_.data() + full_r * s;
            const float* src = full + static_cast<size_t>(experts[s]);
            for (size_t k = 0; k < full_r; ++k) dst[k] = src[k * full_c];
            out.push_back(dst);
        }
        return out;
    }

    // Convenience overload for 1-D vectors (norms, biases).
    const float* get_tensor_1d(const std::string& name, size_t& len) const {
        size_t r, c;
        const float* p = get_tensor(name, r, c);
        if (r != 1 && c != 1) {
            throw std::runtime_error("WeightProvider: " + name + " is not 1D");
        }
        len = (r == 1) ? c : r;
        return p;
    }

    // Retrieve a 1-D vector by length check only.
    const float* get_tensor_1d(const std::string& name) const {
        size_t len;
        return get_tensor_1d(name, len);
    }

private:
    // Scratch for the default get_expert_plane copy-out (const method,
    // mutable so the virtual stays const). Executor usage is sequential,
    // one plane at a time, so a single buffer is safe.
    mutable std::vector<float> scratch_;
};

// Synthetic weight provider for tests: generates random FP32 weights with a seed.
// Exposed in the header for tests.
class SyntheticWeightProvider : public WeightProvider {
public:
    SyntheticWeightProvider(const ModelPlan& plan, int seed) : plan_(plan), rng_(seed) {
        // PRE-GENERATE all tensors in deterministic order so that repeated
        // forwards see identical weights regardless of request order.
        // (Lazy generation would shift the RNG stream between calls.)
        pregenerate_all();
    }

    const float* get_tensor(const std::string& name, size_t& rows, size_t& cols) const override {
        // All tensors are pre-generated in the constructor (deterministic order).
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error("SyntheticWeightProvider: unknown tensor " + name);
        }
        rows = it->second.rows;
        cols = it->second.cols;
        return it->second.data.data();
    }

    // Expert planes: synthetic provider serves FP32 already, so use the
    // base-class copy-out default (no quantized source to dequant from).
private:
    struct TensorData {
        std::vector<float> data;
        size_t rows, cols;
    };

    // Generate all tensors the executor will request, in deterministic order.
    void pregenerate_all() {
        // Global tensors.
        gen_tensor("token_embd.weight");
        gen_tensor("output.weight");
        gen_tensor("output_hc_norm.weight");
        gen_tensor("output_hc_up.weight");
        gen_tensor("output_hc_down.weight");

        // Per-block tensors.
        for (const auto& b : plan_.blocks) {
            const std::string pfx = "blk." + std::to_string(b.index);

            // hc tensors (attn + ffn).
            gen_tensor(pfx + ".hc_attn_norm.weight");
            gen_tensor(pfx + ".hc_attn_down_inject.weight");
            gen_tensor(pfx + ".hc_attn_up.weight");
            gen_tensor(pfx + ".hc_ffn_norm.weight");
            gen_tensor(pfx + ".hc_ffn_down_inject.weight");
            gen_tensor(pfx + ".hc_ffn_up.weight");

            // MoE router + experts.
            gen_tensor(pfx + ".ffn_gate_inp.weight");
            gen_tensor(pfx + ".ffn_gate_exps.weight");
            gen_tensor(pfx + ".ffn_up_exps.weight");
            gen_tensor(pfx + ".ffn_down_exps.weight");
            gen_tensor(pfx + ".ffn_gate_inp_shexp.weight");
            gen_tensor(pfx + ".ffn_gate_shexp.weight");
            gen_tensor(pfx + ".ffn_up_shexp.weight");
            gen_tensor(pfx + ".ffn_down_shexp.weight");

            // Recurrent block tensors.
            if (b.kind == LayerKind::Recurrent) {
                gen_tensor(pfx + ".attn_qkv_gate.weight");
                gen_tensor(pfx + ".ssm_conv1d.weight");
                gen_tensor(pfx + ".ssm_beta_alpha.weight");
                gen_tensor(pfx + ".ssm_a");
                gen_tensor(pfx + ".ssm_dt.bias");
                gen_tensor(pfx + ".ssm_norm.weight");
                gen_tensor(pfx + ".ssm_out.weight");
            }
            // Sparse attention block tensors.
            else {
                gen_tensor(pfx + ".attn_q.weight");
                gen_tensor(pfx + ".attn_k.weight");
                gen_tensor(pfx + ".attn_v.weight");
                gen_tensor(pfx + ".attn_q_norm.weight");
                gen_tensor(pfx + ".attn_k_norm.weight");
                gen_tensor(pfx + ".indexer.q_proj.weight");
                gen_tensor(pfx + ".indexer.k_proj.weight");
                gen_tensor(pfx + ".indexer.q_norm.weight");
                gen_tensor(pfx + ".indexer.k_norm.weight");
                gen_tensor(pfx + ".attn_output.weight");
            }
        }
    }

    // Generate one tensor by name (shape inferred from name + plan).
    void gen_tensor(const std::string& name) {
        if (tensors_.count(name)) return; // already generated

        size_t r = 0, c = 0;
        infer_shape(name, r, c);
        if (r == 0 || c == 0) {
            throw std::runtime_error("SyntheticWeightProvider: cannot infer shape for " + name);
        }

        std::vector<float> data(r * c);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        for (auto& x : data) x = dist(rng_);

        tensors_.emplace(name, TensorData{std::move(data), r, c});
    }

    // Infer shape from tensor name + plan.
    void infer_shape(const std::string& name, size_t& r, size_t& c) const {
        r = 0; c = 0;
        // token_embd GGUF layout is [n_embd, vocab].
        if (name.find("token_embd") != std::string::npos) {
            r = plan_.n_embd; c = plan_.vocab;
        } else if (name.find("output.weight") != std::string::npos) {
            r = plan_.n_embd; c = plan_.vocab;
        } else if (name.find("hc_attn_norm") != std::string::npos ||
                   name.find("hc_ffn_norm") != std::string::npos) {
            r = 1; c = (size_t)plan_.hc * plan_.n_embd;
        } else if (name.find("hc_attn_up") != std::string::npos ||
                   name.find("hc_ffn_up") != std::string::npos) {
            r = (size_t)plan_.low_rank; c = (size_t)plan_.hc * plan_.n_embd;
        } else if (name.find("hc_attn_down_inject") != std::string::npos ||
                   name.find("hc_ffn_down_inject") != std::string::npos) {
            r = (size_t)plan_.hc * plan_.n_embd; c = (size_t)(plan_.low_rank + plan_.hc);
        }
        // MoE expert weights are stacked 3-D tensors.
        if (name.find("ffn_gate_exps") != std::string::npos ||
            name.find("ffn_up_exps") != std::string::npos) {
            const BlockPlan* b = &plan_.blocks[0];
            r = (size_t)plan_.n_embd * b->expert_ffn;
            c = (size_t)b->n_experts;
        } else if (name.find("ffn_down_exps") != std::string::npos) {
            const BlockPlan* b = &plan_.blocks[0];
            r = (size_t)b->expert_ffn * plan_.n_embd;
            c = (size_t)b->n_experts;
        }
        // Attention block tensors (native [in, out] orientation).
        if (name.find("attn_q.weight") != std::string::npos) {
            r = plan_.n_embd; c = 2 * plan_.head_dim * plan_.n_head_q;
        } else if (name.find("attn_k.weight") != std::string::npos ||
                   name.find("attn_v.weight") != std::string::npos) {
            r = plan_.n_embd; c = plan_.head_dim * plan_.n_head_kv;
        } else if (name.find("attn_q_norm.weight") != std::string::npos ||
                   name.find("attn_k_norm.weight") != std::string::npos) {
            r = 1; c = plan_.head_dim;
        } else if (name.find("indexer.q_proj.weight") != std::string::npos) {
            r = plan_.n_embd; c = plan_.idx_dim * plan_.n_idx_head;
        } else if (name.find("indexer.k_proj.weight") != std::string::npos) {
            r = plan_.n_embd; c = plan_.idx_dim;
        } else if (name.find("indexer.q_norm.weight") != std::string::npos ||
                   name.find("indexer.k_norm.weight") != std::string::npos) {
            r = 1; c = plan_.idx_dim;
        } else if (name.find("attn_output.weight") != std::string::npos) {
            r = plan_.n_head_q * plan_.head_dim; c = plan_.n_embd;
        }
        // Recurrent block tensors.
        else if (name.find("attn_qkv_gate.weight") != std::string::npos) {
            const int conv_ch = 2 * plan_.ssm_k_heads * plan_.ssm_state + plan_.ssm_inner;
            r = plan_.n_embd; c = conv_ch + plan_.ssm_inner;
        } else if (name.find("ssm_out.weight") != std::string::npos) {
            r = plan_.ssm_inner; c = plan_.n_embd;
        } else if (name.find("ssm_beta_alpha.weight") != std::string::npos) {
            r = plan_.n_embd; c = 2 * (plan_.ssm_inner / plan_.ssm_state);
        } else if (name.find("ssm_conv1d.weight") != std::string::npos) {
            const int conv_ch = 2 * plan_.ssm_k_heads * plan_.ssm_state + plan_.ssm_inner;
            r = plan_.ssm_conv_kernel; c = conv_ch;
        }
        // Per-head 1-D tensors.
        else if (name.find("ssm_a") != std::string::npos ||
                 name.find("ssm_dt.bias") != std::string::npos) {
            r = 1; c = plan_.ssm_inner / plan_.ssm_state; // per value-head
        }
        else if (name.find("ssm_norm.weight") != std::string::npos) {
            r = 1; c = plan_.ssm_state; // ONE shared norm over state dims
        }
        // Shared expert gate: [n_embd] per token.
        else if (name.find("ffn_gate_inp_shexp") != std::string::npos) {
            r = 1; c = plan_.n_embd;
        }
        // Router logits: [n_embd, n_experts].
        else if (name.find("ffn_gate_inp") != std::string::npos) {
            const BlockPlan* b = &plan_.blocks[0];
            r = plan_.n_embd; c = b->n_experts;
        }
        // Shared expert matrices.
        else if (name.find("ffn_gate_shexp") != std::string::npos ||
                 name.find("ffn_up_shexp") != std::string::npos) {
            const BlockPlan* b = &plan_.blocks[0];
            r = plan_.n_embd; c = b->expert_ffn;
        } else if (name.find("ffn_down_shexp") != std::string::npos) {
            const BlockPlan* b = &plan_.blocks[0];
            r = b->expert_ffn; c = plan_.n_embd;
        }
        // Output mixer.
        else if (name.find("output_hc_norm") != std::string::npos) {
            r = 1; c = (size_t)plan_.hc * plan_.n_embd;
        } else if (name.find("output_hc_up") != std::string::npos) {
            r = plan_.low_rank; c = (size_t)plan_.hc * plan_.n_embd;
        } else if (name.find("output_hc_down") != std::string::npos) {
            r = (size_t)plan_.hc * plan_.n_embd; c = plan_.low_rank;
        }
    }

    ModelPlan plan_;
    std::map<std::string, TensorData> tensors_;
    std::mt19937 rng_;
};

// Forward-pass configuration (runtime knobs, not model geometry).
struct ForwardConfig {
    int max_tokens = 1;        // batch size (n_seq_tokens * n_seqs, but we only do n_seqs=1)
    bool deterministic = true; // enforce reproducible order (for now always true)
    int seed = 42;             // for test-only synthetic weights
};

// M6.4: incremental decode session. Carries the ONLY per-sequence state a
// Qwen4 forward actually needs between tokens:
//   - F-blocks (sparse attention): causal k/v pools. Pooled keys are
//     IMROPE-rotated at ABSOLUTE positions, so decode appends must know
//     the global token index (n_cached below).
//   - R-blocks (DeltaNet): conv1d sliding-window state = the last
//     (conv_k-1) raw qkv rows per recurrent layer. (DeltaNet's per-token
//     state matrix is zero-initialized per token in this reference, and
//     residuals are per-token embeddings — no cross-token residual state.)
// Bytes per layer (FP32):
//   F-block: 2 * n_head_kv * head_dim * 4 per cached token (k+v pools)
//   R-block: (ssm_conv_kernel - 1) * (2*ssm_k_heads*ssm_state
//            + (ssm_inner/ssm_state)*ssm_state) * 4  (conv window, bounded)
// hc streams are per-token (hc_init broadcasts each token's own embedding)
// and cost nothing across steps.
struct DecodeCache {
    bool active = false;          // set after a successful prefill
    int n_cached = 0;             // tokens whose k/v are in the pools

    // R-blocks: conv window state. Per recurrent layer:
    //   conv_rows: [(conv_k-1), conv_ch] raw qkv rows (oldest first);
    //              empty at sequence start (conv zero-pads, see executor).
    std::vector<std::vector<float>> conv_rows;

    // F-blocks: causal k/v pools. Per sparse layer:
    //   k_pool / v_pool: [n_cached, n_head_kv * head_dim] ROTATED keys / raw values.
    std::vector<std::vector<float>> k_pool;
    std::vector<std::vector<float>> v_pool;
};

// GraphExecutor: runs a Qwen4-35B-A3B forward pass on CPU tensors.
// Topology transcribed from qwen4exp.cpp graph() (lines 500-587).
class GraphExecutor {
public:
    GraphExecutor(const ModelPlan& plan, std::shared_ptr<const WeightProvider> weights);

    // Run a forward pass.
    //   tokens: [n_tokens] int32 token IDs
    //   logits_out: [n_tokens, vocab] FP32 logits (caller-allocated)
    // Returns true on success, false on shape error / missing tensor.
    bool forward(const int32_t* tokens, int n_tokens, float* logits_out,
                 const ForwardConfig& cfg = ForwardConfig{}) const;

    // Single-token decode (convenience wrapper for forward with n_tokens=1).
    bool decode_step(int32_t token, float* logits_out,
                     const ForwardConfig& cfg = ForwardConfig{}) const;

    // ---- M6.4 incremental decode (O(1) per token) ----
    // Prefill the prompt, building the DecodeCache (k/v pools + conv
    // windows). Equivalent to forward(prompt) but leaves `cache` ready.
    bool prefill(const int32_t* tokens, int n_tokens, float* logits_last_out,
                 DecodeCache& cache) const;
    // Append one token to the cache and produce its logits. Requires a
    // prior prefill on the same cache. logits_last_out: [vocab].
    bool decode_cached(int32_t token, DecodeCache& cache, float* logits_last_out,
                       const ForwardConfig& cfg = ForwardConfig{}) const;
    // Bytes the cache occupies for this plan (diagnostics / budget checks).
    size_t cache_bytes(const DecodeCache& cache) const;

    // Plan accessor (for tests / diagnostics).
    const ModelPlan& plan() const { return plan_; }
    const WeightProvider& weights() const { return *weights_; }

    // M6.2: optional GPU compute backend (null = pure CPU, default). The
    // logits-head GEMV routes through it when attached and when the call
    // shape is offload-worthy (single token: n_out=vocab). Ownership stays
    // with the caller (the serve tool); the executor never deletes it.
    // NOTE: backend_ is a NON-const mutable pointer — gemv() writes `out`
    // and legitimately needs non-const `this` (a const GemvBackend* would
    // fail to compile: calling a non-const virtual through a const pointer
    // discards qualifiers). The backend object is shared mutable state.
    void set_gemv_backend(GemvBackend* b) const { backend_ = b; }
    GemvBackend* gemv_backend() const { return backend_; }

    // Public for testing.
    bool embed(const int32_t* tokens, int n_tokens, float* emb) const;

    // Retrieve a 2-D matrix tensor. Returns pointer to row-major [rows, cols] data.
    const float* get_matrix(const std::string& name, size_t& rows, size_t& cols) const {
        return weights_->get_tensor(name, rows, cols);
    }

    // Retrieve a 1-D vector tensor (norms, biases).
    const float* get_vector(const std::string& name, size_t& len) const {
        size_t r, c;
        const float* p = weights_->get_tensor(name, r, c);
        if (r != 1 && c != 1) {
            throw std::runtime_error("GraphExecutor: tensor " + name + " is not 1D");
        }
        len = (r == 1) ? c : r;
        return p;
    }

private:
    ModelPlan plan_;
    std::shared_ptr<const WeightProvider> weights_;

    // ---- internal state (reused across forward calls) ----
    mutable std::vector<float> emb_scratch_;        // [n_tokens, n_embd]
    mutable std::vector<float> res_scratch_;        // [n_tokens, hc * n_embd] wide residual
    mutable std::vector<float> mixed_scratch_;      // [n_tokens, n_embd] hc_mix output
    mutable std::vector<float> inject_scratch_;     // [n_tokens, hc] hc inject weights
    mutable std::vector<float> sublayer_out_;       // [n_tokens, n_embd] attention/FFN output
    mutable std::vector<float> ffn_scratch_;        // MoE intermediates
    // M6.5 fused prefill: when non-null, the per-block captures below are
    // filled by forward() so prefill() needs NO second pass. Set by prefill()
    // around forward(), cleared immediately after (RAII guard in prefill).
    mutable DecodeCache* cache_cap_ = nullptr;
    mutable std::vector<std::vector<float>>* cap_conv_rows_ = nullptr;
    mutable std::vector<std::vector<float>>* cap_k_pool_ = nullptr;
    mutable std::vector<std::vector<float>>* cap_v_pool_ = nullptr;
    mutable std::vector<float> attn_scratch_;       // attention qkv, state, etc.
    mutable std::vector<float> scratch_hc_;         // hc_mix scratch (hc_dim + low_rank + hc)
    mutable GemvBackend* backend_ = nullptr;        // M6.2: null = CPU only

    // M6.5: block warmup — prefetch a block's matrix weights in PARALLEL
    // (dequant across the pool) before the token loop. Serial big-tensor
    // dequant measured ~20 s/token of prefill; this turns the per-block
    // first-touch stall into one parallel burst. Best-effort: a provider
    // without a parallel path falls back to the serial default.
    void warm_block(int il) const {
        const std::string p = "blk." + std::to_string(il);
        const BlockPlan* b = plan_.block(il);
        std::vector<std::string> names;
        names.push_back(p + ".hc_attn_norm.weight");
        names.push_back(p + ".hc_attn_down_inject.weight");
        names.push_back(p + ".hc_attn_up.weight");
        names.push_back(p + ".hc_ffn_norm.weight");
        names.push_back(p + ".hc_ffn_down_inject.weight");
        names.push_back(p + ".hc_ffn_up.weight");
        names.push_back(p + ".ffn_gate_inp.weight");
        names.push_back(p + ".ffn_gate_shexp.weight");
        names.push_back(p + ".ffn_up_shexp.weight");
        names.push_back(p + ".ffn_down_shexp.weight");
        if (b && b->kind == LayerKind::Recurrent) {
            names.push_back(p + ".attn_qkv_gate.weight");
            names.push_back(p + ".ssm_conv1d.weight");
            names.push_back(p + ".ssm_beta_alpha.weight");
            names.push_back(p + ".ssm_out.weight");
        } else {
            names.push_back(p + ".attn_q.weight");
            names.push_back(p + ".attn_k.weight");
            names.push_back(p + ".attn_v.weight");
            names.push_back(p + ".attn_q_norm.weight");
            names.push_back(p + ".attn_k_norm.weight");
            names.push_back(p + ".indexer.q_proj.weight");
            names.push_back(p + ".indexer.k_proj.weight");
            names.push_back(p + ".indexer.q_norm.weight");
            names.push_back(p + ".indexer.k_norm.weight");
            names.push_back(p + ".attn_output.weight");
        }
        // Parallel fan-out across the pool: each tensor dequantizes on its
        // own chunk (the provider's parallel block-range path spreads each
        // tensor across cores; several tensors run concurrently).
        pool().parallel_for(0, (uint64_t)names.size(), 1, [&](uint64_t i, uint64_t /*e*/) {
            try {
                weights_->prefetch_tensor(names[i]);
            } catch (...) { /* best-effort warmup; get_tensor re-throws if real */ }
        });
    }

    // Per-block helpers.
    bool run_hc_mix(const float* res, const std::string& prefix,
                    float* mixed, float* inject, int n_tokens) const;
    bool run_hc_combine(float* res, const float* block_out, const float* inject,
                        int n_tokens) const;
    bool run_recurrent_block(int il, const float* mixed, float* out, int n_tokens,
                             std::vector<float>* conv_rows_cap = nullptr) const;
    bool run_sparse_attention_block(int il, const float* mixed, float* out, int n_tokens,
                                    std::vector<float>* k_cap = nullptr,
                                    std::vector<float>* v_cap = nullptr) const;
    // M6.4 cache-aware single-token block variants (decode path only).
    bool run_recurrent_block_cached(int il, const float* mixed, float* out,
                                    std::vector<float>& conv_rows,
                                    std::vector<float>* appended_row) const;
    bool run_sparse_attention_block_cached(int il, const float* mixed, float* out,
                                           const std::vector<float>& k_pool,
                                           const std::vector<float>& v_pool,
                                           int n_kv, std::vector<float>* out_k,
                                           std::vector<float>* out_v) const;
    bool run_moe_ffn(int il, const float* mixed, float* out, int n_tokens) const;
    bool run_final_mixer(const float* res, float* logits, int n_tokens) const;
};

} // namespace neuralix::runtime