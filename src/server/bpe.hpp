#pragma once

#include "server/tokenizer.hpp"
#include <string>
#include <vector>

namespace neuralix::server {

// BPE tokenizer for Qwen4-35B-A3B (tokenizer.ggml.pre = "qwen4").
//
// Semantics transcribed from llama.cpp src/llama-vocab.cpp (2026-12-05 tree):
//   - pre = "qwen4"  -> LLAMA_VOCAB_PRE_TYPE_QWEN35 regex, ignore_merges=true,
//     clean_spaces=false  (llama-vocab.cpp:2616-2620)
//   - ignore_merges: a pre-tokenized word that exists verbatim in the vocab
//     is emitted as ONE token without BPE merging (llama-vocab.cpp:770-773);
//     otherwise standard greedy BPE over the rank table applies.
//   - detokenize: concatenation of token texts (llama.cpp stores raw UTF-8;
//     no byte-to-unicode reversal is applied on the GGUF path).
//
// The Qwen3.5 pre-tokenizer regex (from tokenizer.json, verbatim in
// llama-vocab.cpp:410-414):
//   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
//   |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//   |\p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//   |\s*[\r\n]+
//   |\s+(?!\S)
//   |\s+
class BpeTokenizer {
public:
    explicit BpeTokenizer(const VocabData& vocab) : vocab_(&vocab) {}

    // Encode text to token ids (no bos/eos injection; callers decide).
    std::vector<uint32_t> encode(const std::string& text) const;

    // Decode token ids back to text.
    std::string decode(const std::vector<uint32_t>& ids) const;

    const VocabData& vocab() const { return *vocab_; }

private:
    // Qwen3.5 pre-tokenization: split text into chunks per the regex above.
    std::vector<std::string> pre_tokenize(const std::string& text) const;

    // Greedy BPE on one pre-tokenized word (no ignore_merges shortcut here;
    // the caller checks the vocab first).
    std::vector<uint32_t> bpe_word(const std::string& word) const;

    const VocabData* vocab_;
};

} // namespace neuralix::server