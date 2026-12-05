#pragma once

#include <string>
#include <utility>
#include <vector>

namespace neuralix::server {

// One chat message (text-only; media parts and tool specs are out of scope
// for the serving path — they throw or are dropped, see render_chat).
struct ChatMessage {
    std::string role;       // "system" | "developer" | "user" | "assistant" | "tool"
    std::string content;    // plain text content
    std::string reasoning;  // assistant reasoning_content (optional, ignored for other roles)
    struct ToolCall {
        std::string name;
        std::string id;     // tool_call id (for tool-result ordering)
        std::vector<std::pair<std::string, std::string>> args; // ordered k/v pairs
    };
    std::vector<ToolCall> tool_calls;   // assistant role
    std::string tool_call_id;           // tool role
};

enum class ThinkingMode { Default, On, Off };

struct ChatTemplateOpts {
    // "" => use the default (equivalent to enable_thinking unset + effort unset)
    ThinkingMode enable_thinking = ThinkingMode::Default;
    // "", "xhigh", "high", "low", "off"
    std::string reasoning_effort;
    bool preserve_thinking = true;
    bool add_generation_prompt = true;
};

// Render a conversation with the Qwen4 chat template semantics (transcribed
// from tokenizer.chat_template embedded in the GGUF — the file at
// tests/golden/qwen4_chat_template.jinja is the byte-exact reference).
//
// Scope: text-only messages, no tools list, no media parts. assistant
// reasoning_content is supported. Throws std::invalid_argument on
// unsupported constructs (media part in content is not representable in
// ChatMessage, so it cannot occur).
//
// Verification: tools/chat_golden renders the same cases through Python
// jinja2 + the real template; tests/test_chat_template compares against
// frozen golden files (byte-exact).
std::string render_chat(const std::vector<ChatMessage>& messages,
                        const ChatTemplateOpts& opts = {});

} // namespace neuralix::server