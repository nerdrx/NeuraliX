#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace neuralix::server {

// Tokenizer vocabulary loaded from GGUF metadata (tokenizer.ggml.*).
struct VocabData {
    std::vector<std::string> tokens;          // [id] -> token text (raw UTF-8)
    std::vector<int32_t> token_type;          // 1=NORMAL, 2=CONTROL, 3=USER_DEFINED, 4=UNKNOWN, 5=BPE
    std::vector<std::pair<std::string, std::string>> merges;  // rank-ordered pairs
    std::unordered_map<std::string, uint32_t> rank;           // "A B" merge -> rank
    std::unordered_map<std::string, uint32_t> token_to_id;

    uint32_t bos_id = 0;
    uint32_t eos_id = 0;
    bool add_bos = false;
    bool add_eos = false;
    bool clean_spaces = true;
    std::string pre = "";       // pre-tokenizer id ("qwen4" etc.)
    std::string model = "";     // "gpt2" etc.
    std::string chat_template;  // raw Jinja (rendered by a separate module)
};

// Parse a GGUF file and extract the tokenizer metadata arrays.
// Streams the file with a plain ifstream (no mmap): the vocab arrays total
// ~100-200 MB transiently; the rest of the metadata section is skipped.
// Throws std::runtime_error on malformed/missing keys.
VocabData load_vocab_from_gguf(const std::string& gguf_path);

} // namespace neuralix::server