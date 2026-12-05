#pragma once

#include <string>
#include <vector>
#include <cstdint>

namespace neuralix::runtime {

// Qwen4-35B-A3B layer plan — VERIFIED against the real GGUF (2026-12-05):
//   41 blocks, pattern (RRRF x9) + RRRFF:
//     R = Recurrent (Gated DeltaNet): attn_qkv_gate [2048,12288] + ssm_*
//     F = Sparse attention (QSA): attn_q/k/v + indexer.* tensors
//   Block 1 additionally carries PLE tensors (ple_key/value/conv1d/norm_*).
//   Every block: hc_* hyper-connection tensors (hc=4, low_rank=256),
//   MoE FFN (256 experts top-8, ffn 512) + shared expert (512, sigmoid gate).
//   Final head: output_hc_{norm,down,up} mixer (no separate output norm),
//   MTP taps res_hc [n_embd*hc, T] before the mixer (nextn_predict_layers=1).
// Metadata (qwen4exp.*): head_count=16, head_count_kv=2, key/value_length=256,
//   layer_norm_rms_epsilon=1e-6, expert_count=256, expert_used_count=8,
//   expert_feed_forward_length=512, expert_shared_feed_forward_length=512,
//   hyper_connection.count=4, hyper_connection.low_rank=256,
//   indexer.head_count=4, indexer.top_k=2048, indexer kpool (compress_ratio)=4,
//   ple.ngram_size=3, ple.heads_per_ngram=8, ple.conv_kernel=4,
//   embedding_length_per_layer_input=128, nextn_predict_layers=1.

enum class LayerKind : uint8_t {
    Recurrent,          // DeltaNet linear-attention block
    AttentionSparse,    // QSA block with lightning indexer
};

struct BlockPlan {
    int index = -1;
    LayerKind kind = LayerKind::Recurrent;
    bool ple = false;               // per-layer n-gram embedding block (block 1)
    // MoE is uniform across blocks in this model; kept per-block so a future
    // dense-FFN variant slots in without touching the executor.
    int n_experts = 256;
    int expert_used = 8;
    int expert_ffn = 512;
    bool shared_expert = true;
};

struct ModelPlan {
    int n_layers = 0;
    int n_embd = 2048;
    int hc = 4;                     // hyper_connection.count
    int low_rank = 256;             // hyper_connection.low_rank (hc down rows)
    int head_dim = 256;             // attention.key_length == value_length
    int n_head_q = 16;
    int n_head_kv = 2;
    int idx_dim = 128;              // indexer.key_length
    int n_idx_head = 4;             // indexer.head_count
    int idx_top_k = 2048;           // indexer.top_k
    int kpool = 4;                  // compress_ratio of sparse layers
    int vocab = 248320;
    int ssm_state = 128;            // ssm.state_size (DeltaNet)
    int ssm_inner = 4096;           // ssm.inner_size = h_v * state
    int ssm_k_heads = 16;           // ssm.group_count (DeltaNet q/k heads, GQA group)
    int ssm_conv_kernel = 4;        // ssm_conv1d.weight rows (causal depthwise conv)
    float rms_eps = 1e-6f;          // attention.layer_norm_rms_epsilon
    int ple_ngram = 3;
    int ple_heads_per_ngram = 8;
    int ple_conv_kernel = 4;
    int ple_emb_dim = 128;          // embedding_length_per_layer_input

    std::vector<BlockPlan> blocks;

    [[nodiscard]] std::string pattern() const;
    [[nodiscard]] const BlockPlan* block(int il) const;
    [[nodiscard]] bool valid() const;
};

// Tensor inventory entry (name + dims), enough to classify blocks without
// pulling the whole GGUF parser into the runtime.
struct TensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
};

// Build the plan from a tensor inventory + optional metadata overrides.
// Classification (verified rules):
//   attn_qkv_gate.weight present        -> Recurrent
//   any indexer.* tensor present        -> AttentionSparse
//   ple_key.weight present              -> block.ple = true
// Geometry is DERIVED + cross-checked from tensor dims (qwen4exp.cpp graph):
//   R: ssm_norm[S] -> ssm_state; ssm_out[inner,n_embd] -> ssm_inner;
//      h_v = inner/S; conv_channels = 2*S*ssm_k_heads + inner;
//      attn_qkv_gate out == conv_channels + inner; ssm_conv1d[K,C] -> kernel;
//      ssm_k_heads derived: (qkv_out - 2*inner) / (2*S);
//      ssm_a[h_v], ssm_dt.bias[h_v], ssm_beta_alpha[n_embd,2*h_v]
//   F: attn_k_norm[head_dim]; attn_q out == 2*head_dim*n_head_q;
//      attn_k out == head_dim*n_head_kv; indexer.q_proj out == idx_dim*n_idx_head
//   PLE: ple_key/ple_value in == ple_emb_dim*(ple_ngram-1)*ple_heads_per_ngram,
//      key out == hc*n_embd, value out == n_embd, norms [hc*n_embd],
//      ple_conv1d [K, hc*n_embd]; per_layer_token_embd[dim,*] -> ple_emb_dim
// Throws std::runtime_error on an unclassifiable or inconsistent inventory.
ModelPlan build_plan(const std::vector<TensorSpec>& tensors);

} // namespace neuralix::runtime