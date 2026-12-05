#include "server/tokenizer.hpp"
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <variant>

namespace neuralix::server {
namespace {

// Minimal GGUF metadata walker: reads the header, then steps through KV
// entries, materializing only the tokenizer.* arrays we need and skipping
// everything else structurally. Stream-based (no mmap) so the 33 GB tensor
// region is never touched.

class MetaReader {
public:
    explicit MetaReader(std::istream& in) : in_(in) {}

    bool read_u32(uint32_t& v) { return rd(&v, 4); }
    bool read_u64(uint64_t& v) { return rd(&v, 8); }
    bool read_i32(int32_t& v) { return rd(&v, 4); }
    bool skip(size_t n) { in_.seekg(static_cast<std::streamoff>(n), std::ios::cur); return in_.good(); }

    bool read_string(std::string& s) {
        uint64_t len;
        if (!read_u64(len)) return false;
        if (len > (1ull << 28)) return false; // 256 MB sanity cap
        s.resize(static_cast<size_t>(len));
        if (len && !in_.read(s.data(), static_cast<std::streamoff>(len))) return false;
        return true;
    }

    // Read one value of the given type. Any output buffer may be null
    // (value skipped); string/int arrays append to their vectors.
    bool read_value(uint32_t type, std::vector<std::string>* str_out,
                    std::vector<int32_t>* int_out, std::string* scalar_out,
                    int depth = 0) {
        if (depth > 4) return false;
        std::string tmp;
        auto& scal = scalar_out ? *scalar_out : tmp;
        switch (type) {
            case 0: { uint8_t v;  if (!rd(&v, 1)) return false; scal = std::to_string(v); return true; }
            case 1: { int8_t v;   if (!rd(&v, 1)) return false; scal = std::to_string(v); return true; }
            case 2: { uint16_t v; if (!rd(&v, 2)) return false; scal = std::to_string(v); return true; }
            case 3: { int16_t v;  if (!rd(&v, 2)) return false; scal = std::to_string(v); return true; }
            case 4: { uint32_t v; if (!rd(&v, 4)) return false; scal = std::to_string(v); return true; }
            case 5: { int32_t v;  if (!read_i32(v)) return false;
                        scal = std::to_string(v);
                        if (int_out) int_out->push_back(v);
                        return true; }
            case 6: { float v;    if (!rd(&v, 4)) return false; scal = std::to_string(v); return true; }
            case 7: { uint8_t v;  if (!rd(&v, 1)) return false; scal = v ? "true" : "false"; return true; }
            case 8: {
                if (!read_string(scal)) return false;
                if (str_out) str_out->push_back(scal);
                return true;
            }
            case 9: {
                uint32_t elem_type; uint64_t count;
                if (!read_u32(elem_type)) return false;
                if (!read_u64(count)) return false;
                if (count > (1ull << 31)) return false;
                for (uint64_t i = 0; i < count; ++i) {
                    if (!read_value(elem_type, str_out, int_out, scalar_out, depth + 1)) return false;
                }
                return true;
            }
            case 10: { uint64_t v; if (!rd(&v, 8)) return false; scal = std::to_string(v); return true; }
            case 11: { int64_t v;  if (!rd(&v, 8)) return false; scal = std::to_string(v); return true; }
            case 12: { double v;   if (!rd(&v, 8)) return false; scal = std::to_string(v); return true; }
            default: return false;
        }
    }

private:
    template <typename T>
    bool rd(T* v, size_t n) { return static_cast<bool>(in_.read(reinterpret_cast<char*>(v), n)); }
    std::istream& in_;
};

} // namespace

VocabData load_vocab_from_gguf(const std::string& gguf_path) {
    std::ifstream in(gguf_path, std::ios::binary);
    if (!in) throw std::runtime_error("tokenizer: cannot open " + gguf_path);

    MetaReader rd(in);

    // Header: magic "GGUF" (u32 LE), version u32, tensor_count u64, kv_count u64.
    char magic[4];
    if (!in.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        throw std::runtime_error("tokenizer: not a GGUF file");
    }
    uint32_t version; uint64_t tensor_count, kv_count;
    if (!rd.read_u32(version) || !rd.read_u64(tensor_count) || !rd.read_u64(kv_count)) {
        throw std::runtime_error("tokenizer: truncated header");
    }
    if (version < 2 || version > 3) {
        throw std::runtime_error("tokenizer: unsupported GGUF version " + std::to_string(version));
    }

    VocabData vocab;
    // Per-key materialization buffers. Arrays append; scalars overwrite.
    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        uint32_t type;
        if (!rd.read_string(key)) throw std::runtime_error("tokenizer: truncated KV key");
        if (!rd.read_u32(type)) throw std::runtime_error("tokenizer: truncated KV type");

        const bool want_strings = (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges");
        const bool want_ints = (key == "tokenizer.ggml.token_type");
        const bool want_scalar = (!want_strings && !want_ints &&
                                 (key.rfind("tokenizer.", 0) == 0));

        std::vector<std::string> str_buf;
        std::vector<int32_t> int_buf;
        std::string scalar_buf;

        if (!rd.read_value(type,
                           want_strings ? &str_buf : nullptr,
                           want_ints ? &int_buf : nullptr,
                           want_scalar ? &scalar_buf : nullptr)) {
            throw std::runtime_error("tokenizer: failed reading value of " + key);
        }

        if (key == "tokenizer.ggml.tokens") {
            vocab.tokens = std::move(str_buf);
        } else if (key == "tokenizer.ggml.token_type") {
            vocab.token_type = std::move(int_buf);
        } else if (key == "tokenizer.ggml.merges") {
            // merges are stored as "A B" single strings in GGUF
            vocab.merges.reserve(str_buf.size());
            for (auto& m : str_buf) vocab.merges.emplace_back(m, m);
        } else if (want_scalar) {
            if (key == "tokenizer.ggml.pre") vocab.pre = scalar_buf;
            else if (key == "tokenizer.ggml.model") vocab.model = scalar_buf;
            else if (key == "tokenizer.ggml.eos_token_id") vocab.eos_id = (uint32_t)std::stoul(scalar_buf);
            else if (key == "tokenizer.ggml.bos_token_id") vocab.bos_id = (uint32_t)std::stoul(scalar_buf);
            else if (key == "tokenizer.ggml.add_bos_token") vocab.add_bos = (scalar_buf == "true" || scalar_buf == "1");
            else if (key == "tokenizer.ggml.add_eos_token") vocab.add_eos = (scalar_buf == "true" || scalar_buf == "1");
            else if (key == "tokenizer.ggml.clean_spaces") vocab.clean_spaces = !(scalar_buf == "false" || scalar_buf == "0");
            else if (key == "tokenizer.chat_template") vocab.chat_template = scalar_buf;
        }
    }

    if (vocab.tokens.empty()) throw std::runtime_error("tokenizer: tokenizer.ggml.tokens missing");
    if (vocab.token_type.size() != vocab.tokens.size()) {
        throw std::runtime_error("tokenizer: token_type count != tokens count");
    }

    // Index + merge ranks.
    vocab.token_to_id.reserve(vocab.tokens.size());
    for (size_t i = 0; i < vocab.tokens.size(); ++i) {
        vocab.token_to_id.emplace(vocab.tokens[i], (uint32_t)i);
    }
    vocab.rank.reserve(vocab.merges.size());
    for (size_t i = 0; i < vocab.merges.size(); ++i) {
        vocab.rank.emplace(vocab.merges[i].first, (uint32_t)i);
    }
    return vocab;
}

} // namespace neuralix::server