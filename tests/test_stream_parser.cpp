// Stream parser tests (M5.4).
#include "test_common.hpp"
#include "server/stream_parser.hpp"
#include <iostream>
#include <string>
#include <vector>

using namespace neuralix::server;
static constexpr char GT = 62; // '>' used to build tag literals

// Tag literals from escapes (values verified against the chat template).
static const std::string THINK_O = "<think>";
static const std::string THINK_C = "</think>";
static const std::string CALL_O  = "<|tool_call|>";
static const std::string CALL_C  = "</tool_call|>";
static const std::string FUNC_O  = "<function=";
static const std::string PARAM_O = "<parameter=";
static const std::string PARAM_C = "</parameter>";
static const std::string FUNC_C  = "</function>";

struct Collector {
    std::vector<std::string> reasoning, content;
    std::vector<ToolCallOut> calls;
    void attach(StreamParser& p) {
        p.on_reasoning = [&](const std::string& s) { reasoning.push_back(s); };
        p.on_content   = [&](const std::string& s) { content.push_back(s); };
        p.on_tool_call = [&](const ToolCallOut& c) { calls.push_back(c); };
    }
    std::string joined(const std::vector<std::string>& v) const {
        std::string s;
        for (const auto& x : v) s += x;
        return s;
    }
};

static void test_reasoning_content() {
    std::cout << "Test: reasoning + content... ";
    StreamParser p;
    Collector col;
    col.attach(p);
    std::string full = THINK_O + "internal monologue" + THINK_C + "visible answer";
    for (char c : full) p.feed(std::string(1, c));  // worst-case fragmentation
    p.finish();
    CHECK(col.joined(col.reasoning) == "internal monologue");
    CHECK(col.joined(col.content) == "visible answer");
    std::cout << "PASSED\n";
}

static void test_tool_call() {
    std::cout << "Test: tool call parsing... ";
    StreamParser p;
    Collector col;
    col.attach(p);
    std::string full = "pre " + CALL_O + "\n" + FUNC_O + "get_weather" + GT + "\n" +
                       PARAM_O + "city" + GT + "\nBerlin\n" + PARAM_C + "\n" + FUNC_C + "\n" + CALL_C + " post";
    size_t i = 0;
    size_t sizes[] = {1, 7, 3, 13, 2, 5, 1, 11, 4};
    int k = 0;
    while (i < full.size()) {
        size_t n = sizes[k % 9];
        p.feed(full.substr(i, n));
        i += n;
        ++k;
    }
    p.finish();
    CHECK(col.joined(col.content) == "pre  post");  // parser eats the newline before the close tag as structure
    CHECK(col.calls.size() == 1);
    CHECK(col.calls[0].name == "get_weather");
    CHECK(col.calls[0].args.size() == 1);
    CHECK(col.calls[0].args[0].first == "city");
    CHECK(col.calls[0].args[0].second == "Berlin");
    std::cout << "PASSED\n";
}

static void test_unterminated() {
    std::cout << "Test: unterminated tag flush... ";
    StreamParser p;
    Collector col;
    col.attach(p);
    p.feed("text " + THINK_O + "partial");
    p.finish();
    std::string all = col.joined(col.content) + col.joined(col.reasoning);
    CHECK(all.find("text ") != std::string::npos);
    CHECK(all.find("partial") != std::string::npos);
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "=== Stream Parser Tests (M5.4) ===\n";
    test_reasoning_content();
    test_tool_call();
    test_unterminated();
    std::cout << "=== All tests PASSED ===\n";
    return 0;
}
