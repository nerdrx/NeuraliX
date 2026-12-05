// Chat template golden generator + comparer (M5.4).
// Renders fixed conversation cases with the C++ renderer and prints them
// with ===CASE n=== markers. The Python oracle (tools/chat_golden.py) renders
// the SAME cases with jinja2 + the real GGUF template; outputs are diffed
// byte-for-byte. Golden files live in tests/golden/chat_case_*.txt.
//
// Manual build (not in CMake):
//   g++ -std=c++20 -O2 -I../src ../tools/chat_golden.cpp -L. -lneuralix_core -o chat_golden
#include "server/chat_template.hpp"
#include <iostream>
#include <string>
#include <vector>

using namespace neuralix::server;

struct Case {
    const char* name;
    std::vector<ChatMessage> msgs;
    ChatTemplateOpts opts;
};

static ChatMessage msg(const std::string& role, const std::string& content,
                       const std::string& reasoning = "") {
    ChatMessage m;
    m.role = role;
    m.content = content;
    m.reasoning = reasoning;
    return m;
}

int main() {
    std::vector<Case> cases;

    // 1. Simplest: single user + generation prompt (defaults: effort high).
    cases.push_back({"basic_user", {msg("user", "Hello!")}, {}});

    // 2. System + user.
    cases.push_back({"system_user", {msg("system", "You are helpful."), msg("user", "Hi")}, {}});

    // 3. Multi-turn.
    cases.push_back({"multi_turn",
                     {msg("system", "be brief"), msg("user", "hi"),
                      msg("assistant", "hello", "thinking about it"), msg("user", "bye")},
                     {}});

    // 4. Thinking off.
    {
        Case c;
        c.name = "thinking_off";
        c.msgs = {msg("user", "2+2?"), msg("assistant", "4", "some reasoning")};
        c.opts.enable_thinking = ThinkingMode::Off;
        cases.push_back(c);
    }

    // 5. Reasoning effort low.
    {
        Case c;
        c.name = "effort_low";
        c.msgs = {msg("user", "hey")};
        c.opts.reasoning_effort = "low";
        cases.push_back(c);
    }

    // 6. No generation prompt (full assistant turn rendered).
    {
        Case c;
        c.name = "no_gen_prompt";
        c.msgs = {msg("user", "q"), msg("assistant", "a", "r")};
        c.opts.add_generation_prompt = false;
        cases.push_back(c);
    }

    // 7. preserve_thinking=false: assistant before last user loses reasoning.
    {
        Case c;
        c.name = "preserve_off";
        c.msgs = {msg("user", "u1"), msg("assistant", "a1", "r1"), msg("user", "u2"),
                  msg("assistant", "a2", "r2")};
        c.opts.preserve_thinking = false;
        c.opts.add_generation_prompt = false;
        cases.push_back(c);
    }

    // 8. Tool call round-trip.
    {
        Case c;
        c.name = "tool_call";
        ChatMessage a = msg("assistant", "");
        ChatMessage::ToolCall tc;
        tc.name = "get_weather";
        tc.id = "call_1";
        tc.args = {{"city", "Berlin"}};
        a.tool_calls.push_back(tc);
        ChatMessage t = msg("tool", "sunny, 22C");
        t.tool_call_id = "call_1";
        c.msgs = {msg("user", "weather?"), a, t};
        cases.push_back(c);
    }

    // 9. developer role maps to system.
    cases.push_back({"developer_role", {msg("developer", "dev rules"), msg("user", "x")}, {}});

    // 10. Unicode + newlines in content.
    cases.push_back({"unicode", {msg("user", "你好 🎉\nsecond line")}, {}});

    for (size_t i = 0; i < cases.size(); ++i) {
        const auto& c = cases[i];
        std::string rendered = render_chat(c.msgs, c.opts);
        std::cout << "===CASE " << i << " " << c.name << "===\n";
        std::cout << rendered;
        std::cout << "\n===END " << i << "===\n";
    }
    return 0;
}