#include "server/stream_parser.hpp"
#include <algorithm>
#include <cstring>

namespace neuralix::server {

// Control sequences (must match the chat template / model output exactly).
static constexpr const char* TK_THINK_OPEN  = "<think>";
static constexpr const char* TK_THINK_CLOSE = "</think>";
// Tool-call open: '<|tool_call|>' built from char codes to stay literal-safe.
static constexpr const char* TK_CALL_OPEN   = "<|tool_call|>";
static constexpr const char* TK_CALL_CLOSE  = "</tool_call|>";
static constexpr const char* TK_FUNC_OPEN   = "<function=";
static constexpr const char* TK_FUNC_CLOSE  = "</function>";
static constexpr const char* TK_PARAM_OPEN  = "<parameter=";
static constexpr const char* TK_PARAM_CLOSE = "</parameter>";

static constexpr char LT_CH = 60; // '<'
static constexpr char GT_CH = 62; // '>'

// True if buf_[pos..end) is a proper prefix of any control literal — i.e.
// the tail could still grow into a tag when more data arrives. Used to
// avoid consuming bytes that belong to a not-yet-complete tag.
static bool could_be_partial_tag(const std::string& buf, size_t pos,
                                 const char* const* lits, size_t n_lits) {
    for (size_t l = 0; l < n_lits; ++l) {
        const std::string lit(lits[l]);
        const size_t avail = buf.size() - pos;
        if (avail < lit.size() && avail > 0 &&
            buf.compare(pos, avail, lit, 0, avail) == 0) {
            return true;
        }
    }
    return false;
}

bool StreamParser::starts_with(const std::string& s, size_t pos, const char* lit) {
    const size_t n = std::strlen(lit);
    return s.compare(pos, n, lit) == 0;
}

void StreamParser::feed(const std::string& chunk) {
    buf_ += chunk;
    process();
}

void StreamParser::finish() {
    // Whatever remains is unterminated structure — emit as content so no
    // text is silently lost (a truncated generation shows raw tags).
    if (!buf_.empty()) {
        if (on_content) on_content(buf_);
        buf_.clear();
    }
    if (state_ == State::InToolCall && !current_.name.empty()) {
        if (on_tool_call) on_tool_call(current_);
        current_ = ToolCallOut{};
        state_ = State::Content;
    }
}

void StreamParser::process() {
    // The longest control literal decides how much tail we must retain to
    // avoid splitting a tag across feed() boundaries.
    static const char* const lits[] = {TK_THINK_OPEN, TK_THINK_CLOSE, TK_CALL_OPEN,
                                       TK_CALL_CLOSE, TK_FUNC_OPEN, TK_FUNC_CLOSE,
                                       TK_PARAM_OPEN, TK_PARAM_CLOSE};
    size_t max_lit = 0;
    for (const char* l : lits) max_lit = std::max(max_lit, std::strlen(l));

    size_t i = 0;
    while (i < buf_.size()) {
        if (state_ == State::Content) {
            // find next control literal
            size_t next = std::string::npos;
            std::string hit;
            for (const char* l : lits) {
                size_t p = buf_.find(l, i);
                if (p != std::string::npos && (next == std::string::npos || p < next)) {
                    next = p;
                    hit = l;
                }
            }
            if (next == std::string::npos) {
                // no control tag: emit everything except a possible partial
                // tag at the end (retain max_lit-1 bytes). Never move i
                // backwards — when i is already inside the retain window,
                // just hold and wait for more data.
                size_t safe = buf_.size() > max_lit - 1 ? buf_.size() - (max_lit - 1) : 0;
                if (safe > i) {
                    if (on_content) on_content(buf_.substr(i, safe - i));
                    i = safe;
                }
                break;
            }
            if (next > i && on_content) on_content(buf_.substr(i, next - i));
            i = next + std::strlen(hit.c_str());
            if (hit == TK_THINK_OPEN) state_ = State::Reasoning;
            else if (hit == TK_CALL_OPEN) { state_ = State::InToolCall; current_ = ToolCallOut{}; param_key_.clear(); param_val_.clear(); in_param_ = false; }
            // other literals inside Content are stray — skip
        } else if (state_ == State::Reasoning) {
            size_t p = buf_.find(TK_THINK_CLOSE, i);
            if (p == std::string::npos) {
                size_t safe = buf_.size() > max_lit - 1 ? buf_.size() - (max_lit - 1) : 0;
                if (safe > i) {
                    if (on_reasoning) on_reasoning(buf_.substr(i, safe - i));
                    i = safe;
                }
                break;
            }
            if (p > i && on_reasoning) on_reasoning(buf_.substr(i, p - i));
            i = p + std::strlen(TK_THINK_CLOSE);
            state_ = State::Content;
        } else { // InToolCall
            // Structure: <function=NAME>\n <parameter=K>\nV\n </parameter> ... </function> 
            if (!in_param_ && param_key_.empty() && current_.name.empty()) {
                // skip whitespace between the call-open tag and <function=
                while (i < buf_.size() && (buf_[i] == '\n' || buf_[i] == ' ' || buf_[i] == '\r' || buf_[i] == '\t')) ++i;
                size_t p = buf_.find(TK_FUNC_OPEN, i);
                if (p == std::string::npos) break; // hold: partial tag or stray
                size_t name_start = p + std::strlen(TK_FUNC_OPEN);
                size_t e = buf_.find(GT_CH, name_start);
                if (e == std::string::npos) { i = p; break; } // hold WITH prefix
                if (buf_.find(LT_CH, name_start) != std::string::npos &&
                    buf_.find(LT_CH, name_start) < e) {
                    // '<' inside the name window: malformed — resync past it.
                    i = e + 1;
                    continue;
                }
                current_.name = buf_.substr(name_start, e - name_start);
                i = e + 1;
                continue;
            }
            if (in_param_) {
                // collecting parameter value until '</parameter>'
                size_t p = buf_.find(TK_PARAM_CLOSE, i);
                if (p == std::string::npos) {
                    // hold: i stays at the value start so the partial value
                    // survives in buf_ for the next feed().
                    break;
                }
                // value ends at the newline before </parameter>
                size_t vend = p;
                if (vend > i && buf_[vend - 1] == '\n') --vend;
                param_val_ = buf_.substr(i, vend - i);
                current_.args.emplace_back(param_key_, param_val_);
                in_param_ = false;
                param_key_.clear();
                param_val_.clear();
                i = p + std::strlen(TK_PARAM_CLOSE);
                continue;
            }
            // between params: next is either <parameter=KEY> or the
            // call-terminating close tag (preceded by a newline in the
            // template stream). Whitespace between structures is skipped.
            while (i < buf_.size() && (buf_[i] == '\n' || buf_[i] == '\r' ||
                                       buf_[i] == ' ' || buf_[i] == '\t')) ++i;
            if (i >= buf_.size()) break;
            if (buf_.compare(i, std::strlen(TK_CALL_CLOSE), TK_CALL_CLOSE) == 0) {
                // call ends here (the close tag may appear without a leading
                // newline when the model emits it directly)
                i += std::strlen(TK_CALL_CLOSE);
                if (on_tool_call) on_tool_call(current_);
                current_ = ToolCallOut{};
                state_ = State::Content;
                continue;
            }
            if (buf_.compare(i, std::strlen(TK_PARAM_OPEN), TK_PARAM_OPEN) == 0) {
                size_t key_start = i + std::strlen(TK_PARAM_OPEN);
                size_t e = buf_.find(GT_CH, key_start);
                if (e == std::string::npos) break; // hold WITH prefix
                param_key_ = buf_.substr(key_start, e - key_start);
                i = e + 1;
                while (i < buf_.size() && (buf_[i] == '\n' || buf_[i] == '\r')) ++i;
                in_param_ = true;
                continue;
            }
            // stray bytes inside a tool call — but never consume a tail
            // that could grow into a control tag at the next feed().
            {
                static const char* const all[] = {TK_THINK_OPEN, TK_THINK_CLOSE, TK_CALL_OPEN,
                                                  TK_CALL_CLOSE, TK_FUNC_OPEN, TK_FUNC_CLOSE,
                                                  TK_PARAM_OPEN, TK_PARAM_CLOSE};
                if (could_be_partial_tag(buf_, i, all, sizeof(all) / sizeof(all[0]))) break;
            }
            ++i;
            continue;
        }
    }

    // Retain the unprocessed tail (partial tag + anything held).
    if (i > 0) buf_.erase(0, i);
    (void)max_lit;
}

} // namespace neuralix::server