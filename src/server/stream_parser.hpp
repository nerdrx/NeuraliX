// Streaming output parser (M5.4): splits model output into
//   - reasoning text inside  ... 
//   - visible content outside
//   - tool calls in  ... 
//
// Incremental: feed() accepts arbitrary chunks, emits completed segments
// through callbacks. Never blocks on a partial token at the buffer end —
// incomplete tags are held until more data arrives or finish() flushes.
//
// Format transcribed from the Qwen4 chat template's tool-call syntax:
//   uture\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n...
//   </function>
// (see render_tool_calls in src/server/chat_template.cpp; the closing tag
// is the literal sequence '<' + '/tool_call>').
#pragma once

#include <functional>
#include <string>
#include <vector>

namespace neuralix::server {

struct ToolCallOut {
    std::string name;
    std::vector<std::pair<std::string, std::string>> args; // ordered
};

class StreamParser {
public:
    // Callbacks fire as soon as a segment is unambiguous.
    std::function<void(const std::string&)> on_reasoning;
    std::function<void(const std::string&)> on_content;
    std::function<void(const ToolCallOut&)> on_tool_call;

    // Feed a chunk of generated text. Safe at any boundary.
    void feed(const std::string& chunk);

    // End of generation: flush any trailing partial-tag text as content
    // (an unterminated  never closes — treat as plain text,
    // matching what the user would eventually see rendered).
    void finish();

private:
    enum class State { Content, Reasoning, InToolCall };
    State state_ = State::Content;
    std::string buf_;       // unprocessed tail (may hold a partial tag)
    std::string tool_name_; // collected inside a tool call
    ToolCallOut current_;
    std::string param_key_;
    std::string param_val_;
    bool in_param_ = false;

    // Helpers
    void process();
    static bool starts_with(const std::string& s, size_t pos, const char* lit);
};

} // namespace neuralix::server