#include "runtime/model_plan.hpp"
#include <map>
#include <set>
#include <algorithm>
#include <stdexcept>
#include <sstream>

namespace neuralix::runtime {

std::string ModelPlan::pattern() const {
    std::string s;
    s.reserve(blocks.size());
    for (const auto& b : blocks) {
        s += (b.kind == LayerKind::Recurrent) ? 'R' : 'F';
    }
    return s;
}

const BlockPlan* ModelPlan::block(int il) const {
    if (il < 0 || il >= n_layers) return nullptr;
    return &blocks[(size_t)il];
}

bool ModelPlan::valid() const {
    if (blocks.empty()) return false;
    if ((int)blocks.size() != n_layers) return false;
    for (int il = 0; il < n_layers; ++il) {
        const BlockPlan* b = block(il);
        if (!b || b->index != il) return false;
        if (b->n_experts <= 0 || b->expert_used <= 0 || b->expert_used > b->n_experts) return false;
    }
    return hc > 0 && n_embd > 0 && head_dim > 0 && n_head_q > 0 && n_head_kv > 0
        && n_head_q % n_head_kv == 0
        && ssm_state > 0 && ssm_inner > 0 && ssm_inner % ssm_state == 0
        && ssm_k_heads > 0 && ssm_conv_kernel > 0;
}

namespace {

struct BlockAcc {
    std::set<std::string> keys;             // suffix keys under blk.N.
    std::map<std::string, std::vector<uint64_t>> dims;
};

// extract (block_index, suffix) from a tensor name; false if not a blk tensor
bool split_blk_name(const std::string& name, int& il, std::string& suffix) {
    const std::string prefix = "blk.";
    if (name.compare(0, prefix.size(), prefix) != 0) return false;
    size_t pos = prefix.size();
    size_t digits = 0;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') { ++pos; ++digits; }
    if (digits == 0 || pos >= name.size() || name[pos] != '.') return false;
    il = std::stoi(name.substr(prefix.size(), digits));
    suffix = name.substr(pos + 1);
    return true;
}

// Fetch a tensor's dims, throwing with context when missing / too short.
// Returns by value: GCC 16 -Wdangling-reference rejects ref-returning lookups.
std::vector<uint64_t> need_dims(const BlockAcc& b, const std::string& key,
                                size_t ndims, const std::string& ctx) {
    auto it = b.dims.find(key);
    if (it == b.dims.end() || it->second.size() < ndims) {
        throw std::runtime_error("build_plan: " + ctx + ": missing " + key);
    }
    return it->second;
}

void expect_dim(const std::vector<uint64_t>& d, size_t idx, uint64_t expect,
                const std::string& what) {
    if (d[idx] != expect) {
        std::ostringstream e;
        e << "build_plan: " << what << " (got " << d[idx] << ", expected " << expect << ")";
        throw std::runtime_error(e.str());
    }
}

} // namespace

ModelPlan build_plan(const std::vector<TensorSpec>& tensors) {
    std::map<int, BlockAcc> blk;
    std::map<std::string, std::vector<uint64_t>> top;

    for (const auto& t : tensors) {
        int il;
        std::string suffix;
        if (split_blk_name(t.name, il, suffix)) {
            blk[il].keys.insert(suffix);
            blk[il].dims[suffix] = t.dims;
        } else {
            top[t.name] = t.dims;
        }
    }
    if (blk.empty()) throw std::runtime_error("build_plan: no blk.N.* tensors");

    ModelPlan plan;

    // ---- global geometry from top-level tensors ----
    if (auto it = top.find("token_embd.weight"); it != top.end() && it->second.size() >= 2) {
        plan.n_embd = (int)it->second[0];
        plan.vocab  = (int)it->second[1];
    } else {
        throw std::runtime_error("build_plan: token_embd.weight missing");
    }
    if (auto it = top.find("output.weight"); it != top.end() && it->second.size() >= 2) {
        if ((int)it->second[0] != plan.n_embd) {
            throw std::runtime_error("build_plan: output.weight in-dim != n_embd");
        }
    }
    // PLE engram table [ple_emb_dim, engram_vocab]: first dim is the per-head
    // embedding width (qwen4exp.embedding_length_per_layer_input).
    if (auto it = top.find("per_layer_token_embd.weight"); it != top.end() && !it->second.empty()) {
        plan.ple_emb_dim = (int)it->second[0];
    }

    // ---- per-block classification ----
    int max_il = -1;
    for (const auto& [il, acc] : blk) max_il = std::max(max_il, il);

    for (int il = 0; il <= max_il; ++il) {
        auto it = blk.find(il);
        if (it == blk.end()) {
            std::ostringstream e;
            e << "build_plan: missing blk." << il;
            throw std::runtime_error(e.str());
        }
        const BlockAcc& acc = it->second;

        BlockPlan b;
        b.index = il;

        const bool recurrent = acc.keys.count("attn_qkv_gate.weight") > 0;
        const bool sparse_attn = std::any_of(acc.keys.begin(), acc.keys.end(),
                [](const std::string& k) { return k.rfind("indexer.", 0) == 0; });
        const bool dense_q = acc.keys.count("attn_q.weight") > 0;

        if (recurrent && sparse_attn) {
            throw std::runtime_error("build_plan: block has both recurrent and indexer tensors");
        }
        if (recurrent) {
            b.kind = LayerKind::Recurrent;
        } else if (sparse_attn) {
            b.kind = LayerKind::AttentionSparse;
            if (!dense_q) throw std::runtime_error("build_plan: indexer without attn_q");
        } else if (dense_q) {
            // dense attention exists in the family but not in this file; keep
            // the door open, mark as sparse-with-empty-indexer would be wrong
            throw std::runtime_error("build_plan: dense attention block (unexpected for this model)");
        } else {
            throw std::runtime_error("build_plan: block " + std::to_string(il) + " unclassifiable");
        }

        b.ple = acc.keys.count("ple_key.weight") > 0;

        // geometry cross-checks against block tensors
        if (auto nit = acc.dims.find("hc_attn_norm.weight");
                nit != acc.dims.end() && !nit->second.empty()) {
            const uint64_t hc_dim = nit->second[0];
            if (hc_dim % (uint64_t)plan.n_embd != 0) {
                throw std::runtime_error("build_plan: hc_attn_norm size not a multiple of n_embd");
            }
            const int hc = (int)(hc_dim / plan.n_embd);
            if (plan.blocks.empty()) plan.hc = hc;
            else if (plan.hc != hc) throw std::runtime_error("build_plan: inconsistent hc across blocks");
        }
        if (auto dit = acc.dims.find("hc_attn_down_inject.weight");
                dit != acc.dims.end() && dit->second.size() >= 2) {
            const uint64_t out_rows = dit->second[1];
            if (out_rows <= (uint64_t)plan.hc) {
                throw std::runtime_error("build_plan: hc_down_inject rows <= hc (no low-rank room)");
            }
            const int lr = (int)(out_rows - plan.hc);
            if (plan.blocks.empty()) plan.low_rank = lr;
            else if (plan.low_rank != lr) throw std::runtime_error("build_plan: inconsistent low_rank");
        }
        if (auto git = acc.dims.find("ffn_gate_inp.weight");
                git != acc.dims.end() && git->second.size() >= 2) {
            // router is [n_embd, experts]: the expert count is the OUT dim
            b.n_experts = (int)git->second[1];
        }
        if (auto eut = acc.dims.find("ffn_gate_exps.weight");
                eut != acc.dims.end() && eut->second.size() >= 3) {
            b.expert_ffn = (int)eut->second[1];
            if ((int)eut->second[2] != b.n_experts) {
                throw std::runtime_error("build_plan: ffn_gate_exps expert dim != ffn_gate_inp rows");
            }
        }
        b.expert_used = std::min(b.expert_used, b.n_experts);
        b.shared_expert = acc.keys.count("ffn_up_shexp.weight") > 0;

        plan.blocks.push_back(b);
    }

    plan.n_layers = (int)plan.blocks.size();
    if (max_il + 1 != plan.n_layers) {
        throw std::runtime_error("build_plan: block indices not contiguous from 0");
    }

    // ---- attention geometry from a sparse block's tensors (uniform across F blocks) ----
    for (const auto& b : plan.blocks) {
        if (b.kind != LayerKind::AttentionSparse) continue;
        const BlockAcc& acc = blk[(size_t)b.index];
        const std::string ctx = "blk." + std::to_string(b.index);
        // head_dim from attn_k_norm [head_dim]
        if (auto kt = acc.dims.find("attn_k_norm.weight"); kt != acc.dims.end() && !kt->second.empty()) {
            plan.head_dim = (int)kt->second[0];
        } else {
            throw std::runtime_error("build_plan: sparse block without attn_k_norm");
        }
        // attn_q: [n_embd, 2 * head_dim * n_head_q] (query+gate fused, qwen3next style)
        if (auto qt = acc.dims.find("attn_q.weight"); qt != acc.dims.end() && qt->second.size() >= 2) {
            const uint64_t out = qt->second[1];
            if (out % (2 * (uint64_t)plan.head_dim) != 0) {
                throw std::runtime_error("build_plan: attn_q out-dim not 2*head_dim*n_head_q");
            }
            plan.n_head_q = (int)(out / (2 * (uint64_t)plan.head_dim));
        }
        // attn_k/v: [n_embd, head_dim * n_head_kv]
        if (auto kvt = acc.dims.find("attn_k.weight"); kvt != acc.dims.end() && kvt->second.size() >= 2) {
            if (kvt->second[1] % (uint64_t)plan.head_dim != 0) {
                throw std::runtime_error("build_plan: attn_k out-dim not head_dim*n_head_kv");
            }
            plan.n_head_kv = (int)(kvt->second[1] / (uint64_t)plan.head_dim);
        }
        // indexer.q_proj: [n_embd, idx_dim * n_idx_head]
        if (auto it2 = acc.dims.find("indexer.q_proj.weight"); it2 != acc.dims.end() && it2->second.size() >= 2) {
            plan.n_idx_head = (int)(it2->second[1] / plan.idx_dim);
        }
        if (auto it3 = acc.dims.find("indexer.k_norm.weight"); it3 != acc.dims.end() && !it3->second.empty()) {
            if ((int)it3->second[0] != plan.idx_dim) {
                throw std::runtime_error("build_plan: indexer.k_norm size != indexer.key_length");
            }
        }
        // attn_output: [n_head_q * head_dim, n_embd]
        if (auto ot = acc.dims.find("attn_output.weight"); ot != acc.dims.end() && ot->second.size() >= 2) {
            expect_dim(ot->second, 0, (uint64_t)(plan.n_head_q * plan.head_dim), ctx + ": attn_output rows");
            expect_dim(ot->second, 1, (uint64_t)plan.n_embd, ctx + ": attn_output cols");
        }
        break;   // one F block suffices; geometry is uniform
    }

    // ---- recurrent (DeltaNet) geometry from an R block ----
    // Transcribed from qwen4exp.cpp build_layer_attn_linear:
    //   conv_channels = 2*S*h_k + h_v*S ; qkvz out = conv_channels + h_v*S
    //   ssm_out: [ssm_inner, n_embd]   (ne[0] = inner, the matmul in-dim)
    for (const auto& b : plan.blocks) {
        if (b.kind != LayerKind::Recurrent) continue;
        const BlockAcc& acc = blk[(size_t)b.index];
        const std::string ctx = "blk." + std::to_string(b.index);

        const auto sn = need_dims(acc, "ssm_norm.weight", 1, ctx);
        plan.ssm_state = (int)sn[0];
        const auto so = need_dims(acc, "ssm_out.weight", 2, ctx);
        plan.ssm_inner = (int)so[0];
        expect_dim(so, 1, (uint64_t)plan.n_embd, ctx + ": ssm_out cols != n_embd");
        if (plan.ssm_state <= 0 || plan.ssm_inner % plan.ssm_state != 0) {
            throw std::runtime_error("build_plan: ssm_inner not a multiple of ssm_state");
        }
        const int h_v = plan.ssm_inner / plan.ssm_state;   // value heads

        const auto qkv = need_dims(acc, "attn_qkv_gate.weight", 2, ctx);
        expect_dim(qkv, 0, (uint64_t)plan.n_embd, ctx + ": attn_qkv_gate in-dim != n_embd");
        const uint64_t qkv_out = qkv[1];
        const uint64_t conv_channels = qkv_out - (uint64_t)plan.ssm_inner;
        if (conv_channels <= (uint64_t)plan.ssm_inner ||
                (conv_channels - (uint64_t)plan.ssm_inner) % (2 * (uint64_t)plan.ssm_state) != 0) {
            throw std::runtime_error("build_plan: attn_qkv_gate out-dim inconsistent with ssm geometry");
        }
        plan.ssm_k_heads = (int)((conv_channels - (uint64_t)plan.ssm_inner) / (2 * (uint64_t)plan.ssm_state));

        const auto cv = need_dims(acc, "ssm_conv1d.weight", 2, ctx);
        plan.ssm_conv_kernel = (int)cv[0];
        expect_dim(cv, 1, conv_channels, ctx + ": ssm_conv1d channels != conv_channels");

        // per-head vectors: [h_v] each; fused beta/alpha: [n_embd, 2*h_v]
        { const auto d1 = need_dims(acc, "ssm_a", 1, ctx); expect_dim(d1, 0, (uint64_t)h_v, ctx + ": ssm_a size"); }
        { const auto d1 = need_dims(acc, "ssm_dt.bias", 1, ctx); expect_dim(d1, 0, (uint64_t)h_v, ctx + ": ssm_dt.bias size"); }
        { const auto d2 = need_dims(acc, "ssm_beta_alpha.weight", 2, ctx); expect_dim(d2, 0, (uint64_t)plan.n_embd,
                   ctx + ": ssm_beta_alpha in-dim"); }
        { const auto d2 = need_dims(acc, "ssm_beta_alpha.weight", 2, ctx); expect_dim(d2, 1, 2 * (uint64_t)h_v,
                   ctx + ": ssm_beta_alpha out-dim"); }
        break;   // one R block suffices; geometry is uniform
    }

    // ---- MoE + shared expert geometry, every block ----
    for (const auto& b : plan.blocks) {
        const BlockAcc& acc = blk[(size_t)b.index];
        const std::string ctx = "blk." + std::to_string(b.index);
        const uint64_t E = (uint64_t)b.n_experts;
        const uint64_t F = (uint64_t)b.expert_ffn;
        { const auto d2 = need_dims(acc, "ffn_gate_inp.weight", 2, ctx); expect_dim(d2, 0, (uint64_t)plan.n_embd,
                   ctx + ": ffn_gate_inp in-dim"); }
        { const auto d2 = need_dims(acc, "ffn_gate_inp.weight", 2, ctx); expect_dim(d2, 1, E, ctx + ": ffn_gate_inp experts"); }
        { const auto d3 = need_dims(acc, "ffn_gate_exps.weight", 3, ctx); expect_dim(d3, 0, (uint64_t)plan.n_embd,
                   ctx + ": ffn_gate_exps in-dim"); }
        { const auto d3 = need_dims(acc, "ffn_up_exps.weight", 3, ctx); expect_dim(d3, 1, F, ctx + ": ffn_up_exps ffn-dim"); }
        { const auto d3 = need_dims(acc, "ffn_down_exps.weight", 3, ctx); expect_dim(d3, 0, F, ctx + ": ffn_down_exps in-dim"); }
        { const auto d3 = need_dims(acc, "ffn_down_exps.weight", 3, ctx); expect_dim(d3, 1, (uint64_t)plan.n_embd,
                   ctx + ": ffn_down_exps out-dim"); }
        { const auto d3 = need_dims(acc, "ffn_down_exps.weight", 3, ctx); expect_dim(d3, 2, E, ctx + ": ffn_down_exps experts"); }
        if (b.shared_expert) {
            { const auto d2 = need_dims(acc, "ffn_gate_shexp.weight", 2, ctx); expect_dim(d2, 1, F, ctx + ": ffn_gate_shexp ffn-dim"); }
            { const auto d2 = need_dims(acc, "ffn_up_shexp.weight", 2, ctx); expect_dim(d2, 1, F, ctx + ": ffn_up_shexp ffn-dim"); }
            { const auto d2 = need_dims(acc, "ffn_down_shexp.weight", 2, ctx); expect_dim(d2, 0, F, ctx + ": ffn_down_shexp in-dim"); }
            { const auto d1 = need_dims(acc, "ffn_gate_inp_shexp.weight", 1, ctx); expect_dim(d1, 0, (uint64_t)plan.n_embd,
                       ctx + ": ffn_gate_inp_shexp size"); }
        }
    }

    // ---- PLE geometry, every block flagged ple ----
    // build_ple (qwen4exp.cpp): ple_emb [T, ple_emb_dim*n_heads] with
    // n_heads = (ngram-1)*heads_per_ngram; key -> [hc_dim], value -> [n_embd],
    // grouped norms [hc_dim], depthwise causal conv [kernel, hc_dim].
    const int ple_heads = (plan.ple_ngram - 1) * plan.ple_heads_per_ngram;
    const uint64_t ple_in = (uint64_t)plan.ple_emb_dim * (uint64_t)ple_heads;
    const uint64_t hc_dim = (uint64_t)plan.hc * (uint64_t)plan.n_embd;
    for (const auto& b : plan.blocks) {
        if (!b.ple) continue;
        const BlockAcc& acc = blk[(size_t)b.index];
        const std::string ctx = "blk." + std::to_string(b.index);
        { const auto d2 = need_dims(acc, "ple_key.weight", 2, ctx); expect_dim(d2, 0, ple_in, ctx + ": ple_key in-dim"); }
        { const auto d2 = need_dims(acc, "ple_key.weight", 2, ctx); expect_dim(d2, 1, hc_dim, ctx + ": ple_key out-dim"); }
        { const auto d2 = need_dims(acc, "ple_value.weight", 2, ctx); expect_dim(d2, 0, ple_in, ctx + ": ple_value in-dim"); }
        { const auto d2 = need_dims(acc, "ple_value.weight", 2, ctx); expect_dim(d2, 1, (uint64_t)plan.n_embd,
                   ctx + ": ple_value out-dim"); }
        { const auto d1 = need_dims(acc, "ple_norm_key.weight", 1, ctx); expect_dim(d1, 0, hc_dim, ctx + ": ple_norm_key size"); }
        { const auto d1 = need_dims(acc, "ple_norm_query.weight", 1, ctx); expect_dim(d1, 0, hc_dim, ctx + ": ple_norm_query size"); }
        { const auto d1 = need_dims(acc, "ple_norm_conv.weight", 1, ctx); expect_dim(d1, 0, hc_dim, ctx + ": ple_norm_conv size"); }
        { const auto d2 = need_dims(acc, "ple_conv1d.weight", 2, ctx); expect_dim(d2, 0, (uint64_t)plan.ple_conv_kernel,
                   ctx + ": ple_conv1d kernel"); }
        { const auto d2 = need_dims(acc, "ple_conv1d.weight", 2, ctx); expect_dim(d2, 1, hc_dim, ctx + ": ple_conv1d channels"); }
    }

    if (plan.n_head_q <= 0 || plan.n_head_kv <= 0) {
        // fall back to verified constants only if tensors were silent
        throw std::runtime_error("build_plan: head counts not derivable (attention.head_count_kv is metadata-only)");
    }

    if (!plan.valid()) throw std::runtime_error("build_plan: produced an invalid plan");
    return plan;
}

} // namespace neuralix::runtime