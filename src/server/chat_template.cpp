#include "server/chat_template.hpp"
#include <algorithm>
#include <stdexcept>

namespace neuralix::server {
namespace {

// Control tokens — byte-identical to the GGUF-embedded template
// (verified codepoint-by-codepoint; see tests/golden/).
constexpr const char* TK_IM_S  = "<|im_start|>";
constexpr const char* TK_IM_E  = "<|im_end|>";
constexpr const char* TK_THINK_OPEN  = "<think>";
constexpr const char* TK_THINK_CLOSE = "</think>";
constexpr const char* TK_CALL  = "<tool_call>";
constexpr const char* TK_CALL_E = "</tool_call>";

// JSON-ish string escaping for tool call arguments (tojson parity for the
// values we support: strings pass through, other values are inserted raw —
// the serving path only passes strings).
std::string esc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c);
        }
    }
    return out;
}

std::string resolve_effort(const ChatTemplateOpts& o) {
    // Template lines 103-118 semantics.
    const bool has_effort = !o.reasoning_effort.empty();
    if (has_effort && o.reasoning_effort != "xhigh" && o.reasoning_effort != "high" &&
        o.reasoning_effort != "low" && o.reasoning_effort != "off") {
        throw std::invalid_argument("chat_template: invalid reasoning_effort " + o.reasoning_effort);
    }
    if (o.enable_thinking == ThinkingMode::Default) {
        return has_effort ? o.reasoning_effort : std::string("high");
    }
    if (o.enable_thinking == ThinkingMode::On) {
        if (has_effort && o.reasoning_effort == "off") {
            throw std::invalid_argument("chat_template: conflicting thinking settings "
                                        "(enable_thinking=true + effort=off)");
        }
        return has_effort ? o.reasoning_effort : std::string("high");
    }
    // Off
    if (has_effort && o.reasoning_effort != "off") {
        throw std::invalid_argument("chat_template: conflicting thinking settings "
                                    "(enable_thinking=false + effort!=off)");
    }
    return std::string("off");
}

std::string render_content(const std::string& content) { return content; }

std::string render_tool_calls(const std::vector<ChatMessage::ToolCall>& calls) {
    std::string out;
    for (const auto& c : calls) {
        out += TK_CALL;
        out += "\n<function=";
        out += c.name;
        out += ">\n";
        for (const auto& [k, v] : c.args) {
            out += "<parameter=";
            out += k;
            out += ">\n";
            out += esc(v);
            out += "\n</parameter>\n";
        }
        out += "</function>\n";
        out += TK_CALL_E;
    }
    return out;
}

// Tool-result reordering (template lines 127-183): within a run of tool
// messages following an assistant message with tool_calls, reorder by the
// position of tool_call_id in that assistant's call list; if any id does
// not resolve, keep input order for the whole run.
std::vector<ChatMessage> reorder_tool_runs(const std::vector<ChatMessage>& msgs) {
    std::vector<ChatMessage> out;
    std::vector<std::string> call_ids;
    std::vector<size_t> pending_pos;             // indices into out of pending tool msgs
    std::vector<ChatMessage> pending;            // their messages
    bool unresolved = false;

    for (size_t i = 0; i <= msgs.size(); ++i) {
        const bool sentinel = (i == msgs.size());
        if (sentinel || msgs[i].role != "tool") {
            if (!unresolved) {
                // stable sort pending by position
                std::vector<size_t> ord(pending_pos.size());
                for (size_t k = 0; k < ord.size(); ++k) ord[k] = k;
                std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
                    return pending_pos[a] < pending_pos[b];
                });
                for (size_t k : ord) out.push_back(pending[k]);
            } else {
                for (auto& m : pending) out.push_back(m);
            }
            pending_pos.clear();
            pending.clear();
            unresolved = false;
            if (!sentinel) {
                const auto& m = msgs[i];
                if (m.role == "assistant") {
                    call_ids.clear();
                    for (const auto& c : m.tool_calls) {
                        if (!c.id.empty()) call_ids.push_back(c.id);
                    }
                }
                out.push_back(m);
            }
        } else {
            const auto& m = msgs[i];
            size_t pos = static_cast<size_t>(-1);
            for (size_t k = 0; k < call_ids.size(); ++k) {
                if (m.tool_call_id == call_ids[k]) { pos = k; break; }
            }
            if (pos == static_cast<size_t>(-1)) unresolved = true;
            pending_pos.push_back(pos);
            pending.push_back(m);
        }
    }
    return out;
}

} // namespace

std::string render_chat(const std::vector<ChatMessage>& messages,
                        const ChatTemplateOpts& opts) {
    const std::string effort = resolve_effort(opts);
    std::string out;

    // Header (template line 120 + 125): NO bos token — first output is the
    // system info line: '</think>' + 'system\nReasoning effort is set to {effort}.' then '<tool_call>\n'.
    out += TK_IM_S;
    out += "system\n";
    out += "Reasoning effort is set to ";
    out += effort;
    out += ".";
    out += TK_IM_E;
    out += "\n";
    // (tools list not supported -> skipped, matching `if tools` = false)

    const std::vector<ChatMessage> msgs = reorder_tool_runs(messages);

    // last_user index for preserve_thinking=false (template lines 179-183).
    long last_user = -1;
    if (!opts.preserve_thinking) {
        for (size_t i = 0; i < msgs.size(); ++i) {
            if (msgs[i].role == "user") last_user = static_cast<long>(i);
        }
    }

    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        const std::string role = (m.role == "developer") ? "system" : m.role;
        if (role == "system" || role == "user") {
            out += TK_IM_S;
            out += role;
            out += "\n";
            out += render_content(m.content);
            out += TK_IM_E;
            out += "\n";
        } else if (role == "assistant") {
            std::string reasoning;
            if (!(opts.preserve_thinking == false && static_cast<long>(i) < last_user)) {
                reasoning = m.reasoning;
            }
            std::string trimmed = m.content; // content | trim
            while (!trimmed.empty() && (trimmed.front() == ' ' || trimmed.front() == '\n' ||
                                        trimmed.front() == '\r' || trimmed.front() == '\t')) trimmed.erase(trimmed.begin());
            while (!trimmed.empty() && (trimmed.back() == ' ' || trimmed.back() == '\n' ||
                                        trimmed.back() == '\r' || trimmed.back() == '\t')) trimmed.pop_back();

            out += TK_IM_S;
            out += "assistant\n";
            // think_completion: empty tags when effort off and no reasoning,
            // else reasoning wrapped in thinking tags.
            if (effort == "off" && reasoning.empty()) {
                out += TK_THINK_OPEN;
                out += TK_THINK_CLOSE;
            } else {
                out += TK_THINK_OPEN;
                out += reasoning;
                out += TK_THINK_CLOSE;
            }
            out += trimmed;
            if (!m.tool_calls.empty()) out += render_tool_calls(m.tool_calls);
            out += TK_IM_E; // assistant turn ends with '
            out += "\n";
        } else if (role == "tool") {
            out += TK_IM_S;
            out += "tool\n";
            out += render_content(m.content);
            out += "\n";
            out += TK_IM_E;
            out += "\n";
        } else {
            throw std::invalid_argument("chat_template: unexpected role " + m.role);
        }
    }

    if (opts.add_generation_prompt) {
        out += TK_IM_S;
        out += "assistant\n";
        out += TK_THINK_OPEN;
        if (effort == "off") out += TK_THINK_CLOSE;
    }
    return out;
}

} // namespace neuralix::server