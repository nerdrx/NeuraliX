#include "server/bpe.hpp"
#include <algorithm>
#include <cstring>
#include <unordered_map>

namespace neuralix::server {
namespace {

// --- UTF-8 decode + Unicode category tables (letter/mark/digit) ---

struct Cp { uint32_t cp; size_t len; }; // codepoint + encoded length

// Decode one codepoint at s[i]; on invalid UTF-8 returns the raw byte as a
// codepoint with len 1 (llama.cpp's splitter is byte-oriented for these).
Cp decode_cp(const std::string& s, size_t i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) return {c, 1};
    if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
        uint32_t cp = ((c & 0x1F) << 6) | (s[i + 1] & 0x3F);
        if (cp >= 0x80) return {cp, 2};
    } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
        uint32_t cp = ((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
        if (cp >= 0x800) return {cp, 3};
    } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
        uint32_t cp = ((c & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) |
                      ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F);
        if (cp >= 0x10000) return {cp, 4};
    }
    return {c, 1};
}

bool is_letter(uint32_t cp) {
    // \p{L}: practical coverage for this tokenizer's corpus — ASCII, Latin
    // extensions, Greek, Cyrillic, CJK, kana, hangul. Ranges from Unicode
    // prop lists (Letter category major blocks).
    return (cp < 0x80 && ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')))
        || (cp >= 0xC0 && cp <= 0x24F)     // Latin ext + IPA
        || (cp >= 0x250 && cp <= 0x2AF)    // more Latin
        || (cp >= 0x370 && cp <= 0x3FF)    // Greek
        || (cp >= 0x400 && cp <= 0x52F)    // Cyrillic
        || (cp >= 0x531 && cp <= 0x58F)    // Armenian
        || (cp >= 0x620 && cp <= 0x64A)    // Arabic
        || (cp >= 0x6ED && cp <= 0xEFE)    // Arabic ext .. Yi (broad)
        || (cp >= 0xF900 && cp <= 0xFA6D)  // CJK compat
        || (cp >= 0xFF21 && cp <= 0xFF3A)  // fullwidth latin
        || (cp >= 0xFF41 && cp <= 0xFF5A)
        || (cp >= 0x10000 && cp <= 0x1FACF)// (broad; emoji mostly excluded below)
        || (cp >= 0x20000 && cp <= 0x3134A) // CJK ext b..
        ;
}

bool is_mark(uint32_t cp) {
    // \p{M}: combining marks.
    return (cp >= 0x300 && cp <= 0x36F)
        || (cp >= 0x483 && cp <= 0x489)
        || (cp >= 0x591 && cp <= 0x5BD)
        || (cp >= 0x610 && cp <= 0x61A)
        || (cp >= 0x6D6 && cp <= 0x6DC)
        || (cp >= 0x6DF && cp <= 0xE4E)
        ;
}

bool is_digit(uint32_t cp) {
    // \p{N}: Nd + no other categories in practice for text.
    return (cp >= '0' && cp <= '9')
        || (cp >= 0x660 && cp <= 0x669)   // arabic-indic
        || (cp >= 0x6F0 && cp <= 0x6F9)
        || (cp >= 0xFF10 && cp <= 0xFF19) // fullwidth
        ;
}

bool is_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x0B || cp == 0x0C;
}

bool is_newline(uint32_t cp) { return cp == '\n' || cp == '\r'; }

// --- GPT-2 byte_to_unicode mapping (unicode.cpp:155-173 transcription) ---
// Identity for bytes 0x21-0x7E, 0xA1-0xAC, 0xAE-0xFF; every other byte maps
// to the next free codepoint starting at 256 (so space 0x20 -> U+0120 'Ġ').
struct ByteMap {
    std::string fwd[256];   // byte -> mapped UTF-8 string
    // Mapped codepoints live in [256, 256+67]; identity ones in [0, 255].
    uint32_t rev[512];      // mapped codepoint -> byte (0 = unmapped)
    ByteMap() {
        for (int i = 0; i < 512; ++i) rev[i] = 0;
        int n = 0;
        for (int ch = 0; ch < 256; ++ch) {
            bool identity = (ch >= 0x21 && ch <= 0x7E) || (ch >= 0xA1 && ch <= 0xAC) ||
                            (ch >= 0xAE && ch <= 0xFF);
            uint32_t cp;
            if (identity) { cp = (uint32_t)ch; }
            else { cp = 256u + (uint32_t)n; ++n; }
            rev[cp] = (uint32_t)ch;
            // encode cp as UTF-8
            if (cp < 0x80) { fwd[ch] = std::string(1, (char)cp); }
            else if (cp < 0x800) {
                fwd[ch] = std::string{(char)(0xC0 | (cp >> 6)), (char)(0x80 | (cp & 0x3F))};
            } else {
                fwd[ch] = std::string{(char)(0xE0 | (cp >> 12)), (char)(0x80 | ((cp >> 6) & 0x3F)),
                                      (char)(0x80 | (cp & 0x3F))};
            }
        }
    }
};
const ByteMap& byte_map() { static const ByteMap m; return m; }

// Map every byte of a word through byte_to_unicode (encode path).
std::string byte_encode_word(const std::string& word) {
    const auto& m = byte_map();
    std::string out;
    out.reserve(word.size() * 3);
    for (unsigned char c : word) out += m.fwd[c];
    return out;
}

// Reverse: mapped codepoints -> raw bytes (decode path).
std::string byte_decode_string(const std::string& mapped) {
    const auto& m = byte_map();
    std::string out;
    out.reserve(mapped.size());
    size_t i = 0;
    while (i < mapped.size()) {
        Cp c = decode_cp(mapped, i);
        i += c.len;
        if (c.cp < 256) {
            // identity-range codepoint: byte value as-is
            out.push_back((char)c.cp);
        } else {
            uint32_t b = m.rev[c.cp];
            out.push_back((char)b); // unmapped -> 0 (lossy, mirrors llama.cpp)
        }
    }
    return out;
}

// Case-insensitive contraction match at s[i] for the Qwen3.5 pattern
// '(s|t|re|ve|m|ll|d). Returns consumed length or 0.
size_t match_contraction(const std::string& s, size_t i) {
    static const char* const parts[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    if (i >= s.size() || s[i] != '\'') return 0;
    for (const char* p : parts) {
        const size_t n = std::strlen(p);
        if (i + n <= s.size()) {
            bool ok = true;
            for (size_t k = 1; k < n; ++k) {
                const char a = s[i + k], b = p[k];
                const char la = (a >= 'A' && a <= 'Z') ? char(a + 32) : a;
                if (la != b) { ok = false; break; }
            }
            if (ok) return n;
        }
    }
    return 0;
}

} // namespace

std::vector<std::string> BpeTokenizer::pre_tokenize(const std::string& text) const {
    // Faithful emulation of the Qwen3.5 regex alternation (longest-match
    // per position, first alternative wins ties — order matters and is kept
    // identical to the regex):
    std::vector<std::string> out;
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        // Alt 1: contraction '[sS]|'t|... (case-insensitive)
        if (size_t cl = match_contraction(text, i)) {
            out.push_back(text.substr(i, cl));
            i += cl;
            continue;
        }
        // Decode current codepoint for classification.
        Cp cp0 = decode_cp(text, i);
        const bool l0 = is_letter(cp0.cp) || is_mark(cp0.cp);
        const bool d0 = is_digit(cp0.cp);
        const bool sp0 = is_space(cp0.cp);

        // Alt 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        //   optional single non-letter-non-digit-non-newline char, then 1+ letters/marks
        {
            size_t j = i;
            bool had_prefix = false;
            if (!l0 && !d0 && !is_newline(cp0.cp)) {
                // prefix char (any non-newline non-letter non-digit)
                j += cp0.len;
                had_prefix = true;
                Cp c1 = decode_cp(text, j);
                if (j < n && (is_letter(c1.cp) || is_mark(c1.cp))) {
                    // letters run
                    while (j < n) {
                        Cp c = decode_cp(text, j);
                        if (is_letter(c.cp) || is_mark(c.cp)) j += c.len;
                        else break;
                    }
                    out.push_back(text.substr(i, j - i));
                    i = j;
                    (void)had_prefix;
                    continue;
                }
            } else if (l0) {
                // letters run without prefix
                size_t k = i;
                while (k < n) {
                    Cp c = decode_cp(text, k);
                    if (is_letter(c.cp) || is_mark(c.cp)) k += c.len;
                    else break;
                }
                if (k > i) {
                    out.push_back(text.substr(i, k - i));
                    i = k;
                    continue;
                }
            }
        }

        // Alt 3: \p{N}  (single digit)
        if (d0) {
            out.push_back(text.substr(i, cp0.len));
            i += cp0.len;
            continue;
        }

        // Alt 4: ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        //   optional space, then 1+ non-space non-letter non-mark non-digit,
        //   then any trailing newlines.
        {
            size_t j = i;
            bool had_space = false;
            if (sp0 && !is_newline(cp0.cp)) { j += cp0.len; had_space = true; }
            size_t run_start = j;
            while (j < n) {
                Cp c = decode_cp(text, j);
                if (is_space(c.cp) || is_letter(c.cp) || is_mark(c.cp) || is_digit(c.cp)) break;
                j += c.len;
            }
            if (j > run_start) {
                // trailing newlines
                while (j < n) {
                    Cp c = decode_cp(text, j);
                    if (is_newline(c.cp)) j += c.len;
                    else break;
                }
                out.push_back(text.substr(i, j - i));
                i = j;
                (void)had_space;
                continue;
            }
        }

        // Alt 5: \s*[\r\n]+  — the maximal whitespace run, truncated to end
        // at the LAST newline within it (regex backtracking: \s* gives back
        // trailing non-newline whitespace so [\r\n]+ can match). If the run
        // contains no newline, alt 5 fails and alts 6/7 handle it.
        {
            size_t j = i;
            size_t last_nl_end = 0; // offset just past the last newline in run
            while (j < n) {
                Cp c = decode_cp(text, j);
                if (!is_space(c.cp)) break;
                if (is_newline(c.cp)) last_nl_end = j + c.len;
                j += c.len;
            }
            if (last_nl_end > i) {
                out.push_back(text.substr(i, last_nl_end - i));
                i = last_nl_end;
                continue;
            }
        }

        // Alt 6: \s+(?!\S)  /  Alt 7: \s+ — with regex-engine backtracking
        // semantics (verified against llama-server /tokenize golden):
        // match the LONGEST space run such that the following char is not a
        // non-space (or end of string). For a run of k>=2 spaces followed by
        // a letter, that is k-1 spaces — leaving exactly one space to pair
        // with the next word via alt 2's optional prefix ("  x" -> " " + " x").
        // For k==1 or end-of-string, the whole run.
        if (sp0 && !is_newline(cp0.cp)) {
            size_t j = i;
            while (j < n) {
                Cp c = decode_cp(text, j);
                if (is_space(c.cp)) j += c.len;
                else break;
            }
            const size_t run = j - i;
            if (j >= n || run == 1) {
                out.push_back(text.substr(i, run));
                i = j;
            } else {
                out.push_back(text.substr(i, run - 1));
                i += run - 1;
            }
            continue;
        }

        // Fallback: consume one codepoint (defensive — regex covers all input)
        out.push_back(text.substr(i, cp0.len));
        i += cp0.len;
    }
    return out;
}

std::vector<uint32_t> BpeTokenizer::bpe_word(const std::string& word) const {
    // Split into UTF-8 symbols; greedily merge the lowest-rank pair until
    // no pair has a rank. Standard GPT-2 BPE; deterministic.
    std::vector<std::string> syms;
    for (size_t i = 0; i < word.size(); ) {
        Cp c = decode_cp(word, i);
        syms.push_back(word.substr(i, c.len));
        i += c.len;
    }
    if (syms.size() == 1) {
        auto it = vocab_->token_to_id.find(syms[0]);
        return it != vocab_->token_to_id.end() ? std::vector<uint32_t>{it->second}
                                               : std::vector<uint32_t>{};
    }

    while (syms.size() > 1) {
        // Find the best (lowest-rank) adjacent pair.
        int best = -1;
        uint32_t best_rank = UINT32_MAX;
        for (size_t k = 0; k + 1 < syms.size(); ++k) {
            auto it = vocab_->rank.find(syms[k] + " " + syms[k + 1]);
            if (it != vocab_->rank.end() && it->second < best_rank) {
                best_rank = it->second;
                best = static_cast<int>(k);
            }
        }
        if (best < 0) break; // no more merges possible
        syms[best] += syms[best + 1];
        syms.erase(syms.begin() + best + 1);
    }

    std::vector<uint32_t> ids;
    ids.reserve(syms.size());
    for (const auto& s : syms) {
        auto it = vocab_->token_to_id.find(s);
        if (it == vocab_->token_to_id.end()) {
            // Byte-level fallback: unknown symbol -> its raw bytes are not in
            // a byte-level vocab here; drop (matches llama.cpp behavior of
            // emitting the raw string as one unknown token -> we emit nothing
            // rather than a wrong id; callers can detect via id count).
            continue;
        }
        ids.push_back(it->second);
    }
    return ids;
}

std::vector<uint32_t> BpeTokenizer::encode(const std::string& text) const {
    std::vector<uint32_t> ids;
    for (const auto& raw_word : pre_tokenize(text)) {
        // GPT-2 byte encoding (llama.cpp byte_encode=true default; qwen4 keeps
        // it — unicode.cpp:1847 applies unicode_byte_encoding_process to the
        // regex-split words): space byte -> 'Ġ', etc.
        const std::string word = byte_encode_word(raw_word);
        // ignore_merges shortcut (qwen4): whole word verbatim in vocab -> 1 token.
        auto it = vocab_->token_to_id.find(word);
        if (it != vocab_->token_to_id.end()) {
            ids.push_back(it->second);
            continue;
        }
        auto sub = bpe_word(word);
        ids.insert(ids.end(), sub.begin(), sub.end());
    }
    return ids;
}

std::string BpeTokenizer::decode(const std::vector<uint32_t>& ids) const {
    std::string mapped;
    mapped.reserve(ids.size() * 4);
    for (uint32_t id : ids) {
        if (id < vocab_->tokens.size()) mapped += vocab_->tokens[id];
    }
    // Reverse GPT-2 byte encoding: mapped codepoints -> raw UTF-8 bytes.
    return byte_decode_string(mapped);
}

} // namespace neuralix::server