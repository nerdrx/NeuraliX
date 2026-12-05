// M4.1 model_plan tests: synthetic tensor inventories that must classify
// correctly, plus inconsistency rejections, plus an env-gated real-model
// check (NEURALIX_TEST_GGUF) validating the 41-block Qwen4-35B-A3B pattern.
//
// Synthetic geometry (self-consistent with build_plan's cross-checks):
//   n_embd=64 vocab=100 | hc=2 low_rank=4 -> hc_dim=128
//   R: ssm_state=8 h_v=4 (inner=32) h_k=2 -> conv_channels=2*8*2+32=64,
//      attn_qkv_gate [64, 64+32=96], conv1d [4, 64]
//   F: head_dim=16 n_head_q=2 n_head_kv=1, idx_dim=128 n_idx_head=1
//   MoE: E=4 ffn=16 + shared | PLE: emb_dim=8, heads=(3-1)*8=16 -> ple_in=128
#include "runtime/model_plan.hpp"
#include "gguf/gguf_parser.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "test_common.hpp"

using namespace neuralix::runtime;

namespace {

const int kNE = 64, kVocab = 100, kHC = 2, kLR = 4;
const int kHCDim = kHC * kNE;                 // 128
const int kSsmS = 8, kSsmHV = 4, kSsmHK = 2; // state, value heads, q/k heads
const int kSsmInner = kSsmS * kSsmHV;        // 32
const int kConvCh = 2 * kSsmS * kSsmHK + kSsmInner; // 64
const int kHD = 16, kNQ = 2, kNKV = 1;
const int kE = 4, kFFN = 16;
const int kPleEmbDim = 8, kPleHeads = 16;    // (ngram-1)*heads_per_ngram
const int kPleIn = kPleEmbDim * kPleHeads;   // 128

using TS = TensorSpec;

std::vector<TS> moe_tensors(int il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    return {
        {p + "ffn_gate_inp.weight",      {kNE, kE}},
        {p + "ffn_gate_exps.weight",     {kNE, kFFN, kE}},
        {p + "ffn_up_exps.weight",       {kNE, kFFN, kE}},
        {p + "ffn_down_exps.weight",     {kFFN, kNE, kE}},
        {p + "ffn_gate_shexp.weight",    {kNE, kFFN}},
        {p + "ffn_up_shexp.weight",      {kNE, kFFN}},
        {p + "ffn_down_shexp.weight",    {kFFN, kNE}},
        {p + "ffn_gate_inp_shexp.weight",{kNE}},
    };
}

std::vector<TS> hc_tensors(int il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    return {
        {p + "hc_attn_norm.weight",       {kHCDim}},
        {p + "hc_attn_down_inject.weight",{kHCDim, kLR + kHC}},
        {p + "hc_attn_up.weight",         {kLR, kHCDim}},
        {p + "hc_ffn_norm.weight",        {kHCDim}},
        {p + "hc_ffn_down_inject.weight", {kHCDim, kLR + kHC}},
        {p + "hc_ffn_up.weight",          {kLR, kHCDim}},
    };
}

std::vector<TS> recurrent_tensors(int il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    return {
        {p + "attn_qkv_gate.weight",   {kNE, kConvCh + kSsmInner}},
        {p + "ssm_beta_alpha.weight",  {kNE, 2 * kSsmHV}},
        {p + "ssm_conv1d.weight",      {4, kConvCh}},
        {p + "ssm_a",                  {kSsmHV}},
        {p + "ssm_dt.bias",            {kSsmHV}},
        {p + "ssm_norm.weight",        {kSsmS}},
        {p + "ssm_out.weight",         {kSsmInner, kNE}},
    };
}

std::vector<TS> sparse_tensors(int il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    return {
        {p + "attn_q.weight",       {kNE, 2 * kHD * kNQ}},
        {p + "attn_q_norm.weight",  {kHD}},
        {p + "attn_k.weight",       {kNE, kHD * kNKV}},
        {p + "attn_k_norm.weight",  {kHD}},
        {p + "attn_v.weight",       {kNE, kHD * kNKV}},
        {p + "attn_output.weight",  {kHD * kNQ, kNE}},
        {p + "indexer.q_proj.weight", {kNE, 128}},
        {p + "indexer.q_norm.weight", {128}},
        {p + "indexer.k_proj.weight", {kNE, 128}},
        {p + "indexer.k_norm.weight", {128}},
    };
}

std::vector<TS> ple_tensors(int il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    return {
        {p + "ple_key.weight",       {kPleIn, kHCDim}},
        {p + "ple_value.weight",     {kPleIn, kNE}},
        {p + "ple_norm_key.weight",  {kHCDim}},
        {p + "ple_norm_query.weight",{kHCDim}},
        {p + "ple_norm_conv.weight", {kHCDim}},
        {p + "ple_conv1d.weight",    {4, kHCDim}},
    };
}

// Build a full synthetic inventory for a layer pattern ("R"/"F" per block).
// ple_at: block index that carries PLE tensors (-1 = none).
std::vector<TS> synth_inventory(const std::string& pattern, int ple_at = -1) {
    std::vector<TS> v = {
        {"token_embd.weight", {kNE, kVocab}},
        {"output.weight",     {kNE, kVocab}},
        {"per_layer_token_embd.weight", {kPleEmbDim, 1000}},
    };
    for (size_t il = 0; il < pattern.size(); ++il) {
        auto core = hc_tensors((int)il);
        if (pattern[il] == 'R') {
            auto r = recurrent_tensors((int)il);
            core.insert(core.end(), r.begin(), r.end());
        } else {
            auto f = sparse_tensors((int)il);
            core.insert(core.end(), f.begin(), f.end());
        }
        auto m = moe_tensors((int)il);
        core.insert(core.end(), m.begin(), m.end());
        if ((int)il == ple_at) {
            auto p = ple_tensors((int)il);
            core.insert(core.end(), p.begin(), p.end());
        }
        v.insert(v.end(), core.begin(), core.end());
    }
    return v;
}

bool throws_runtime(const std::vector<TS>& inv) {
    try {
        (void)build_plan(inv);
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

} // namespace

void test_classify_rrrf() {
    std::cout << "Test: classify RRRF synthetic inventory... ";
    const auto inv = synth_inventory("RRRF", /*ple_at=*/-1);
    const ModelPlan plan = build_plan(inv);

    CHECK(plan.n_layers == 4);
    CHECK(plan.pattern() == "RRRF");
    CHECK(plan.valid());
    CHECK(plan.block(0)->kind == LayerKind::Recurrent);
    CHECK(plan.block(1)->kind == LayerKind::Recurrent);
    CHECK(plan.block(2)->kind == LayerKind::Recurrent);
    CHECK(plan.block(3)->kind == LayerKind::AttentionSparse);
    CHECK(plan.block(-1) == nullptr);
    CHECK(plan.block(4) == nullptr);

    // geometry derived from tensors, not defaults
    CHECK(plan.n_embd == kNE);
    CHECK(plan.vocab == kVocab);
    CHECK(plan.hc == kHC);
    CHECK(plan.low_rank == kLR);
    CHECK(plan.ple_emb_dim == kPleEmbDim);   // from per_layer_token_embd [8, 1000]
    CHECK(plan.head_dim == kHD);
    CHECK(plan.n_head_q == kNQ);
    CHECK(plan.n_head_kv == kNKV);
    CHECK(plan.ssm_state == kSsmS);
    CHECK(plan.ssm_inner == kSsmInner);
    CHECK(plan.ssm_k_heads == kSsmHK);       // (64-32)/(2*8) = 2
    CHECK(plan.ssm_conv_kernel == 4);
    CHECK(plan.idx_dim == 128);
    CHECK(plan.n_idx_head == 1);             // q_proj out 128 / idx_dim 128

    for (int il = 0; il < 4; ++il) {
        const BlockPlan* b = plan.block(il);
        CHECK(b && b->index == il);
        CHECK(b->n_experts == kE);
        CHECK(b->expert_used == kE);         // min(default 8, n_experts 4)
        CHECK(b->expert_ffn == kFFN);
        CHECK(b->shared_expert);
        CHECK(!b->ple);
    }
    std::cout << "PASSED\n";
}

void test_full_41_topology() {
    std::cout << "Test: full 41-block topology (RRRF x9 + RRRFF)... ";
    std::string pattern;
    for (int i = 0; i < 9; ++i) pattern += "RRRF";
    pattern += "RRRFF";
    CHECK(pattern.size() == 41);

    const auto inv = synth_inventory(pattern, /*ple_at=*/1);
    const ModelPlan plan = build_plan(inv);

    CHECK(plan.n_layers == 41);
    CHECK(plan.pattern() == pattern);
    CHECK(plan.valid());
    int ple_count = 0;
    for (int il = 0; il < 41; ++il) {
        const BlockPlan* b = plan.block(il);
        CHECK(b->index == il);
        const char expect = pattern[(size_t)il];
        CHECK((b->kind == LayerKind::Recurrent) == (expect == 'R'));
        if (b->ple) ++ple_count;
        CHECK(b->ple == (il == 1));          // only block 1 carries PLE
    }
    CHECK(ple_count == 1);
    std::cout << "PASSED\n";
}

void test_rejections() {
    std::cout << "Test: inconsistent inventories are rejected... ";
    const std::string pat = "RRRF";
    const auto base = synth_inventory(pat, -1);

    // no blk tensors at all
    std::vector<TS> no_blk;
    no_blk.push_back({"token_embd.weight", {kNE, kVocab}});
    CHECK(throws_runtime(no_blk));

    // token_embd missing
    {
        auto v = base;
        v.erase(std::remove_if(v.begin(), v.end(), [](const TS& t) {
            return t.name == "token_embd.weight";
        }), v.end());
        CHECK(throws_runtime(v));
    }
    // middle block missing
    {
        auto v = base;
        v.erase(std::remove_if(v.begin(), v.end(), [](const TS& t) {
            return t.name.compare(0, 6, "blk.1.") == 0;
        }), v.end());
        CHECK(throws_runtime(v));
    }
    // output.weight in-dim mismatch
    {
        auto v = base;
        for (auto& t : v) if (t.name == "output.weight") t.dims = {kNE + 1, kVocab};
        CHECK(throws_runtime(v));
    }
    // unclassifiable block (strip attn + ssm/indexer tensors of blk.0)
    {
        auto v = base;
        v.erase(std::remove_if(v.begin(), v.end(), [](const TS& t) {
            return t.name.compare(0, 6, "blk.0.") == 0 &&
                   (t.name.find("attn") != std::string::npos ||
                    t.name.find("ssm") != std::string::npos ||
                    t.name.find("indexer") != std::string::npos);
        }), v.end());
        CHECK(throws_runtime(v));
    }
    // both recurrent and indexer markers in one block
    {
        auto v = base;
        auto f = sparse_tensors(0);   // add F tensors to an R block
        v.insert(v.end(), f.begin(), f.end());
        CHECK(throws_runtime(v));
    }
    // indexer without attn_q
    {
        auto v = base;
        v.erase(std::remove_if(v.begin(), v.end(), [](const TS& t) {
            return t.name == "blk.3.attn_q.weight";
        }), v.end());
        CHECK(throws_runtime(v));
    }
    // dense attn_q without indexer (unexpected family member)
    {
        auto v = base;
        v.erase(std::remove_if(v.begin(), v.end(), [](const TS& t) {
            return t.name.compare(0, 9, "blk.3.ind") == 0;
        }), v.end());
        CHECK(throws_runtime(v));
    }
    // hc mismatch across blocks
    {
        auto v = base;
        for (auto& t : v)
            if (t.name == "blk.1.hc_attn_norm.weight") t.dims = {4 * kNE};
        CHECK(throws_runtime(v));
    }
    // low_rank mismatch across blocks (consistency is checked on hc_attn_down_inject)
    {
        auto v = base;
        for (auto& t : v)
            if (t.name == "blk.1.hc_attn_down_inject.weight") t.dims = {kHCDim, kLR + kHC - 1};
        CHECK(throws_runtime(v));
    }
    // expert dim mismatch: ffn_gate_exps [NE, FFN, E+1]
    {
        auto v = base;
        for (auto& t : v)
            if (t.name == "blk.0.ffn_gate_exps.weight") t.dims = {kNE, kFFN, kE + 1};
        CHECK(throws_runtime(v));
    }
    // ssm geometry: qkv_gate out-dim inconsistent
    {
        auto v = base;
        for (auto& t : v)
            if (t.name == "blk.0.attn_qkv_gate.weight") t.dims = {kNE, kConvCh + kSsmInner + 1};
        CHECK(throws_runtime(v));
    }
    // ssm_out cols != n_embd
    {
        auto v = base;
        for (auto& t : v)
            if (t.name == "blk.0.ssm_out.weight") t.dims = {kSsmInner, kNE + 1};
        CHECK(throws_runtime(v));
    }
    // conv1d channels != conv_channels
    {
        auto v = base;
        for (auto& t : v)
            if (t.name == "blk.0.ssm_conv1d.weight") t.dims = {4, kConvCh + 1};
        CHECK(throws_runtime(v));
    }
    // PLE in-dim mismatch
    {
        auto v = synth_inventory(pat, /*ple_at=*/2);
        for (auto& t : v)
            if (t.name == "blk.2.ple_key.weight") t.dims = {kPleIn - 1, kHCDim};
        CHECK(throws_runtime(v));
    }
    // PLE value out-dim mismatch
    {
        auto v = synth_inventory(pat, /*ple_at=*/2);
        for (auto& t : v)
            if (t.name == "blk.2.ple_value.weight") t.dims = {kPleIn, kNE + 1};
        CHECK(throws_runtime(v));
    }
    std::cout << "PASSED\n";
}

// Env-gated: build the plan from the REAL model's tensor inventory and
// validate against the verified Qwen4-35B-A3B topology.
void test_real_model_optional() {
    std::cout << "Test: real-model plan validation... ";

    const char* path = std::getenv("NEURALIX_TEST_GGUF");
    if (!path) {
        std::cout << "SKIPPED (set NEURALIX_TEST_GGUF to enable)\n";
        return;
    }

    auto result = neuralix::gguf::GGUFParser::parse_file(path);
    CHECK(result.has_value());
    auto& file = result.value();
    CHECK(file.tensors.size() == 912);

    std::vector<TS> inv;
    inv.reserve(file.tensors.size());
    for (const auto& t : file.tensors) inv.push_back({t.name, t.dimensions});

    const ModelPlan plan = build_plan(inv);   // throws on inconsistency

    // verified pattern: (RRRF x9) + RRRFF, 41 blocks, PLE on block 1 only
    std::string expect;
    for (int i = 0; i < 9; ++i) expect += "RRRF";
    expect += "RRRFF";
    CHECK(plan.n_layers == 41);
    CHECK(plan.pattern() == expect);
    CHECK(plan.valid());
    CHECK(plan.block(0)->kind == LayerKind::Recurrent);
    CHECK(plan.block(3)->kind == LayerKind::AttentionSparse);
    CHECK(plan.block(36)->kind == LayerKind::Recurrent);
    CHECK(plan.block(39)->kind == LayerKind::AttentionSparse);
    CHECK(plan.block(40)->kind == LayerKind::AttentionSparse);

    // verified geometry (metadata + tensor shapes, 2026-12-05)
    CHECK(plan.n_embd == 2048);
    CHECK(plan.vocab == 248320);
    CHECK(plan.hc == 4);
    CHECK(plan.low_rank == 256);
    CHECK(plan.head_dim == 256);
    CHECK(plan.n_head_q == 16);
    CHECK(plan.n_head_kv == 2);
    CHECK(plan.idx_dim == 128);
    CHECK(plan.n_idx_head == 4);
    CHECK(plan.ssm_state == 128);
    CHECK(plan.ssm_inner == 4096);
    CHECK(plan.ssm_k_heads == 16);
    CHECK(plan.ssm_conv_kernel == 4);
    CHECK(plan.ple_emb_dim == 128);

    int ple_count = 0;
    for (int il = 0; il < 41; ++il) {
        const BlockPlan* b = plan.block(il);
        CHECK(b->n_experts == 256);
        CHECK(b->expert_used == 8);
        CHECK(b->expert_ffn == 512);
        CHECK(b->shared_expert);
        if (b->ple) ++ple_count;
        CHECK(b->ple == (il == 1));
    }
    CHECK(ple_count == 1);

    std::cout << "PASSED (pattern=" << plan.pattern() << ")\n";
}

int main() {
    std::cout << "\n=== Model Plan Unit Tests (M4.1) ===\n\n";
    try {
        test_classify_rrrf();
        test_full_41_topology();
        test_rejections();
        test_real_model_optional();
        std::cout << "\n=== All tests PASSED ===\n\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTest FAILED: " << e.what() << "\n\n";
        return 1;
    }
}