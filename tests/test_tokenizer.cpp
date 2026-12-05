// Tokenizer tests (M5.3).
// 1. Synthetic-vocab unit tests: pre-tokenizer + BPE mechanics (no model needed).
// 2. Env-gated real-vocab tests (NEURALIX_TEST_GGUF): load the 248K vocab from
//    the real GGUF, verify structure + encode/decode round-trips.
#include "test_common.hpp"
#include "server/tokenizer.hpp"
#include "server/bpe.hpp"
#include <cstdlib>
#include <iostream>
#include <string>

using namespace neuralix::server;

static VocabData make_synth_vocab() {
    // Byte-encoded alphabet (matches the real Qwen4 vocab convention:
    // space -> U+0120 'Ġ' via GPT-2 byte_to_unicode).
    VocabData v;
    v.tokens = {"a", "b", "ab", "abc", "x"};
    v.token_type.assign(v.tokens.size(), 1);
    v.merges = {{"a b", "a b"}, {"ab c", "ab c"}};
    v.token_to_id.clear();
    for (size_t i = 0; i < v.tokens.size(); ++i) v.token_to_id[v.tokens[i]] = (uint32_t)i;
    v.rank.clear();
    for (size_t i = 0; i < v.merges.size(); ++i) v.rank[v.merges[i].first] = (uint32_t)i;
    v.eos_id = 4;
    v.pre = "qwen4";
    return v;
}

static void test_pretokenize() {
    std::cout << "Test: pre-tokenizer + BPE mechanics... ";
    auto v = make_synth_vocab();
    BpeTokenizer tok(v);

    // ignore_merges: "ab" is verbatim in vocab -> ONE token, no merging.
    auto ids = tok.encode("ab");
    CHECK(ids.size() == 1);
    CHECK(ids[0] == 2);

    // BPE path: "abb" not in vocab -> merge a+b (rank 0) -> "ab","b".
    auto ids2 = tok.encode("abb");
    CHECK(ids2.size() == 2);
    CHECK(ids2[0] == 2); // "ab"
    CHECK(ids2[1] == 1); // "b"

    // Round-trip through decode.
    CHECK(tok.decode(ids2) == "abb");
    std::cout << "PASSED\n";
}

static void test_byte_encoding() {
    std::cout << "Test: GPT-2 byte encoding... ";
    auto v = make_synth_vocab();
    // space must map to 'Ġ' (U+0120 = c4 a0 in UTF-8)
    v.tokens.push_back(std::string("\xc4\xa0") + "c"); // 'Ġc'
    v.token_to_id[v.tokens.back()] = (uint32_t)v.tokens.size() - 1;
    v.token_type.push_back(1);
    BpeTokenizer tok(v);
    auto ids = tok.encode(" c");
    CHECK(ids.size() == 1);
    CHECK(ids[0] == 5);
    CHECK(tok.decode(ids) == " c");
    std::cout << "PASSED\n";
}

static void test_real_vocab() {
    std::cout << "Test: real GGUF vocab... ";
    const char* path = std::getenv("NEURALIX_TEST_GGUF");
    if (!path || !*path) {
        std::cout << "SKIPPED (NEURALIX_TEST_GGUF unset)\n";
        return;
    }
    try {
        auto v = load_vocab_from_gguf(path);
        CHECK(v.tokens.size() == 248320);
        CHECK(v.merges.size() == 247587);
        CHECK(v.pre == "qwen4");
        CHECK(v.model == "gpt2");
        CHECK(v.eos_id == 248046);
        // sanity: token texts non-empty, ids dense
        for (size_t i = 0; i < v.tokens.size(); ++i) {
            CHECK(!v.tokens[i].empty() || i < 10); // some empties may exist in specials; tolerate head
            if (i > 100 && v.tokens[i].empty()) { std::cout << "FAILED: empty token at " << i << "\n"; return; }
        }
        std::cout << "PASSED (vocab=" << v.tokens.size() << " merges=" << v.merges.size()
                  << " pre=" << v.pre << ")\n";

        // Round-trip tests on the real tokenizer.
        BpeTokenizer tok(v);
        const char* samples[] = {
            "Hello, world!",
            "The quick brown fox jumps over the lazy dog.",
            "neuralix inference engine",
            "  leading and trailing spaces  ",
            "multi\nline\ntext\r\nhere",
            "don't stop believing — 你好，世界",
            "12345 67.89 -42",
            "emoji: 🎉🐾✨ test",
        };
        int rt_fail = 0;
        for (const char* s : samples) {
            std::string text(s);
            auto ids = tok.encode(text);
            std::string back = tok.decode(ids);
            if (back != text) {
                std::cout << "ROUNDTRIP MISMATCH: [" << text << "] -> " << ids.size()
                          << " ids -> [" << back << "]\n";
                rt_fail++;
            }
        }
        CHECK(rt_fail == 0);
        std::cout << "round-trip: " << (rt_fail ? "FAILED" : "OK") << "\n";
    } catch (const std::exception& e) {
        std::cout << "FAILED: " << e.what() << "\n";
    }
}

int main() {
    std::cout << "=== Tokenizer Unit Tests (M5.3) ===\n";
    test_pretokenize();
    test_byte_encoding();
    test_real_vocab();
    std::cout << "=== Done ===\n";
    return 0;
}