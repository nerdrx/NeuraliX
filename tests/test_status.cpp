// M5.6 status dashboard framework tests:
//  - registry merges module JSON, tolerates broken modules, injects HTML
//  - ETA honesty: null until a real token rate exists
//  - history/error rings wrap at their caps
//  - generator ProgressHook fires prefill-then-decode in order; returning
//    false aborts generation (finish=Aborted) — the client-cancel path
#include "test_common.hpp"
#include "runtime/graph_executor.hpp"
#include "runtime/model_plan.hpp"
#include "server/generator.hpp"
#include "server/json.hpp"
#include "server/status.hpp"
#include "server/status_modules.hpp"

#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace neuralix::server;
using namespace neuralix::runtime;

namespace {

// A trivial module for registry-merge tests.
class DummyModule : public StatusModule {
public:
    std::string name() const override { return "dummy"; }
    std::string json() const override { return R"({"answer":42})"; }
    std::string html() const override {
        return "<div class=\"panel\" id=\"mod-dummy\">dummy</div>";
    }
};

// A module whose json() is garbage — the registry must not break the envelope.
class BrokenModule : public StatusModule {
public:
    std::string name() const override { return "broken"; }
    std::string json() const override { return "{not json!!"; }
};

ModelPlan make_tiny_plan() {
    ModelPlan p;
    p.n_layers = 2;
    p.n_embd = 16;
    p.hc = 2;
    p.low_rank = 4;
    p.head_dim = 8;
    p.n_head_q = 2;
    p.n_head_kv = 1;
    p.idx_dim = 4;
    p.n_idx_head = 1;
    p.idx_top_k = 2;
    p.kpool = 1;
    p.vocab = 32;
    p.ssm_state = 4;
    p.ssm_inner = 16; // h_v = 4
    p.ssm_k_heads = 2;
    p.ssm_conv_kernel = 3;
    p.rms_eps = 1e-6f;
    p.ple_ngram = 2;
    p.ple_heads_per_ngram = 1;
    p.ple_conv_kernel = 2;
    p.ple_emb_dim = 8;

    BlockPlan b0;
    b0.index = 0;
    b0.kind = LayerKind::Recurrent;
    b0.ple = false;
    b0.n_experts = 4;
    b0.expert_used = 2;
    b0.expert_ffn = 8;
    b0.shared_expert = true;
    p.blocks.push_back(b0);

    BlockPlan b1;
    b1.index = 1;
    b1.kind = LayerKind::AttentionSparse;
    b1.ple = true; // block 1 has PLE
    b1.n_experts = 4;
    b1.expert_used = 2;
    b1.expert_ffn = 8;
    b1.shared_expert = true;
    p.blocks.push_back(b1);

    return p;
}

} // namespace

void test_registry_merge() {
    std::cout << "Test: registry merges modules, tolerates broken ones... ";
    StatusRegistry reg;
    reg.add(std::make_unique<DummyModule>());
    reg.add(std::make_unique<BrokenModule>());
    CHECK(reg.size() == 2);

    std::string j = reg.json_all();
    JsonValue v = json_parse(j); // must not throw
    CHECK(v.is_object());
    const JsonValue* mods = v.find("modules");
    CHECK(mods != nullptr);
    CHECK(mods->find("dummy") != nullptr);
    CHECK(mods->find("dummy")->find("answer") != nullptr);
    CHECK(mods->find("dummy")->find("answer")->as_int() == 42);
    // Broken module -> null fragment, envelope still valid.
    const JsonValue* broken = mods->find("broken");
    CHECK(broken != nullptr);
    CHECK(broken->is_null());

    std::string h = reg.html_all();
    CHECK(h.find("{{MODULES}}") == std::string::npos); // marker consumed
    CHECK(h.find("mod-dummy") != std::string::npos);   // fragment injected
    std::cout << "PASSED\n";
}

void test_eta_honesty() {
    std::cout << "Test: ETA is null until a real rate exists... ";
    ServerStatus st;
    auto mod = make_request_module(st);

    // Idle: no tokens, no rate -> eta must be null.
    JsonValue j = json_parse(mod->json());
    CHECK(j.find("eta_sec") != nullptr);
    CHECK(j.find("eta_sec")->is_null());
    CHECK(j.find("phase_name")->as_string() == "idle");

    // Decoding with a real rate: eta = remaining / rate.
    st.req.phase.store(2);
    st.req.tokens_done.store(2);
    st.req.tokens_requested.store(12);
    st.req.tok_per_sec.store(5.0);
    j = json_parse(mod->json());
    CHECK(!j.find("eta_sec")->is_null());
    CHECK(j.find("eta_sec")->as_number() > 1.9 && j.find("eta_sec")->as_number() < 2.1);
    CHECK(j.find("phase_name")->as_string() == "decode");

    // Rate zero (e.g. stalled) -> still null, never fabricated.
    st.req.tok_per_sec.store(0.0);
    j = json_parse(mod->json());
    CHECK(j.find("eta_sec")->is_null());
    std::cout << "PASSED\n";
}

void test_rings() {
    std::cout << "Test: history/error rings wrap at caps... ";
    ServerStatus st;
    for (int i = 0; i < 25; ++i) {
        RequestRecord r;
        r.id = static_cast<uint64_t>(i);
        r.completion_tokens = 3;
        r.prompt_tokens = 7;
        st.record_request(r);
    }
    CHECK(st.history.size() == ServerStatus::kHistoryCap);
    CHECK(st.history.front().id == 5); // oldest kept is 25-20
    CHECK(st.tokens_total.load() == 75);
    // M5.8: prompt tokens accumulate too, and at_ms is auto-filled.
    CHECK(st.prompt_tokens_total.load() == 175);
    CHECK(st.history.front().at_ms > 0);

    for (int i = 0; i < 12; ++i) {
        st.record_error(static_cast<uint64_t>(i), "e" + std::to_string(i));
    }
    CHECK(st.errors.size() == ServerStatus::kErrorCap);
    CHECK(st.errors.front().message == "e2");
    std::cout << "PASSED\n";
}

// Regression for the M5.6 dashboard bug the user reported ("only the build
// card has data"): module fragments register window.__nx.<name> in inline
// <script> tags at parse time, so the shell's init MUST appear before them
// in the assembled page — otherwise every renderer throws on registration
// and panels stay on placeholders. Encode the browser's execution order.
void test_page_script_order() {
    std::cout << "Test: page shell inits window.__nx before module scripts... ";
    StatusRegistry reg;
    class FragModule : public StatusModule {
    public:
        std::string name() const override { return "frag"; }
        std::string json() const override { return "{}"; }
        std::string html() const override {
            return "<div id=\"mod-frag\"><script>"
                   "window.__nx.frag=function(d,el){el.textContent='x';};"
                   "</script></div>";
        }
    };
    reg.add(std::make_unique<FragModule>());
    std::string h = reg.html_all();
    const std::string init = "window.__nx = window.__nx || {}";
    const std::string frag = "window.__nx.frag=";
    size_t p_init = h.find(init);
    size_t p_frag = h.find(frag);
    CHECK(p_init != std::string::npos); // shell carries the init
    CHECK(p_frag != std::string::npos); // fragment carried its renderer
    CHECK(p_init < p_frag);              // init executes FIRST
    std::cout << "PASSED\n";
}

void test_generator_hook() {
    std::cout << "Test: generator ProgressHook order + cancel... ";
    ModelPlan plan = make_tiny_plan();
    auto weights = std::make_shared<SyntheticWeightProvider>(plan, 42);
    Generator gen(plan, weights);

    GenerationConfig cfg;
    cfg.max_new_tokens = 8;

    // Pass 1: no cancel — expect exactly 1 prefill + 8 decode events, in order.
    std::vector<std::pair<int, uint64_t>> events;
    bool ok = gen.generate({3, 7}, cfg, nullptr, nullptr,
                           [&](RequestPhase ph, uint64_t done, uint64_t) {
                               events.emplace_back(static_cast<int>(ph), done);
                               return true;
                           });
    CHECK(ok);
    CHECK(events.size() == 9);
    CHECK(events[0].first == static_cast<int>(RequestPhase::Prefill));
    CHECK(events[0].second == 0);
    for (int i = 1; i <= 8; ++i) {
        CHECK(events[i].first == static_cast<int>(RequestPhase::Decode));
        CHECK(events[i].second == static_cast<uint64_t>(i));
    }

    // Pass 2: cancel after 3 tokens — generation must stop with Aborted.
    GenerationResult res;
    ok = gen.generate({3, 7}, cfg, nullptr, &res,
                      [&](RequestPhase, uint64_t done, uint64_t) {
                          return done < 3; // false on the 3rd token's event
                      });
    CHECK(ok); // cancel is a normal result, not an executor failure
    CHECK(res.finish == FinishReason::Aborted);
    CHECK(res.generated.size() == 3);
    std::cout << "PASSED\n";
}

void test_cancel_token_isolation() {
    std::cout << "Test: cancel tokens are per-request, not global... ";
    ServerStatus st;
    // Mirror RealBackend's hook logic for two hypothetical concurrent
    // generations: A owns token 7, B owns token 8.
    auto hook_for = [&st](uint64_t my_token) {
        return [my_token, &st](RequestPhase, uint64_t, uint64_t) -> bool {
            return !cancel_targeted(st.req.cancel_token.load(), my_token);
        };
    };
    st.req.cancel_token.store(7); // client of A disconnected
    CHECK(!hook_for(7)(RequestPhase::Decode, 1, 10)); // A aborts
    CHECK(hook_for(8)(RequestPhase::Decode, 1, 10));  // B keeps generating
    // Token 0 = "no scope": never aborts anything.
    st.req.cancel_token.store(0);
    CHECK(hook_for(0)(RequestPhase::Decode, 1, 10));
    CHECK(!cancel_targeted(99, 0));
    CHECK(!cancel_targeted(0, 5));
    CHECK(cancel_targeted(42, 42));
    std::cout << "PASSED\n";
}

void test_generator_token_cancel() {
    std::cout << "Test: generator aborts via cancel token (e2e)... ";
    ModelPlan plan = make_tiny_plan();
    auto weights = std::make_shared<SyntheticWeightProvider>(plan, 42);
    Generator gen(plan, weights);

    GenerationConfig cfg;
    cfg.max_new_tokens = 16;
    cfg.cancel_token = 42;

    ServerStatus st;
    GenerationResult res;
    // Hook mirrors RealBackend: abort only when token 42 is cancelled.
    bool ok = gen.generate({3, 7}, cfg, nullptr, &res,
                           [&st, &cfg](RequestPhase, uint64_t done, uint64_t) -> bool {
                               if (done == 4) st.req.cancel_token.store(42);
                               return !cancel_targeted(st.req.cancel_token.load(),
                                                       cfg.cancel_token);
                           });
    CHECK(ok);
    CHECK(res.finish == FinishReason::Aborted);
    CHECK(res.generated.size() == 4);

    // A request WITHOUT the token is untouched by the same cancel store.
    st.req.cancel_token.store(0);
    GenerationResult res2;
    ok = gen.generate({3, 7}, cfg, nullptr, &res2,
                      [&st](RequestPhase, uint64_t, uint64_t) -> bool {
                          st.req.cancel_token.store(42); // someone cancels 42
                          return !cancel_targeted(st.req.cancel_token.load(), 99);
                      });
    CHECK(ok);
    CHECK(res2.finish != FinishReason::Aborted); // token 99 != 42: unaffected
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "=== Status Dashboard Framework Tests ===\n";
    test_registry_merge();
    test_eta_honesty();
    test_rings();
    test_page_script_order();
    test_generator_hook();
    test_cancel_token_isolation();
    test_generator_token_cancel();
    std::cout << "=== All status tests PASSED ===\n";
    return 0;
}