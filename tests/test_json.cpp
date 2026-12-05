// JSON module tests (M5.2): parse/dump round-trips, escape handling,
// surrogate pairs, strict error rejection, builder API.
#include "test_common.hpp"
#include "server/json.hpp"

#include <stdexcept>
#include <string>

using namespace neuralix::server;

static void test_scalars() {
    std::cout << "Test: scalars... ";
    CHECK(json_parse("null").is_null());
    CHECK(json_parse("true").as_bool() == true);
    CHECK(json_parse("false").as_bool() == false);
    CHECK(json_parse("42").as_number() == 42.0);
    CHECK(json_parse("-3.5").as_number() == -3.5);
    CHECK(json_parse("1e3").as_number() == 1000.0);
    CHECK(json_parse("\"hi\"").as_string() == "hi");
    CHECK(json_parse("  7  ").as_number() == 7.0); // surrounding ws
    std::cout << "PASSED\n";
}

static void test_string_escapes() {
    std::cout << "Test: string escapes... ";
    CHECK(json_parse("\"a\\nb\"").as_string() == "a\nb");
    CHECK(json_parse("\"q\\\"q\"").as_string() == "q\"q");
    CHECK(json_parse("\"s\\\\s\"").as_string() == "s\\s");
    CHECK(json_parse("\"tab\\there\"").as_string() == "tab\there");
    CHECK(json_parse("\"slash\\/ok\"").as_string() == "slash/ok");
    CHECK(json_parse("\"\\u0041\"").as_string() == "A");
    // Surrogate pair: U+1F600 = \uD83D\uDE00
    CHECK(json_parse("\"\\uD83D\\uDE00\"").as_string() == "\xF0\x9F\x98\x80");
    // Lone surrogate passes through as 3-byte UTF-8 of the code point.
    CHECK(json_parse("\"\\uD83D\"").as_string() == "\xED\xA0\xBD");
    // Control char escape in output.
    const JsonValue v = json_str("a\nb");
    CHECK(json_dump(v) == "\"a\\nb\"");
    std::cout << "PASSED\n";
}

static void test_structures() {
    std::cout << "Test: structures... ";
    const std::string src =
        "{\"model\":\"nx\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
        "\"stream\":true,\"temp\":0.7,\"nested\":{\"a\":[1,2,3]},\"n\":null}";
    const JsonValue v = json_parse(src);
    CHECK(v.is_object());
    CHECK(v.find("model")->as_string() == "nx");
    CHECK(v.find("stream")->as_bool() == true);
    CHECK(v.find("temp")->as_number() == 0.7);
    CHECK(v.find("n")->is_null());
    const JsonArray& msgs = v.find("messages")->as_array();
    CHECK(msgs.size() == 1);
    CHECK(msgs[0].find("role")->as_string() == "user");
    CHECK(msgs[0].find("content")->as_string() == "hi");
    CHECK(v.find("nested")->find("a")->as_array().size() == 3);
    // Missing key -> nullptr, wrong-type access -> fallback.
    CHECK(v.find("nope") == nullptr);
    CHECK(v.find("model")->as_int(99) == 99);
    std::cout << "PASSED\n";
}

static void test_roundtrip() {
    std::cout << "Test: parse/dump round-trip... ";
    const char* docs[] = {
        "null", "true", "123", "-0.5", "1e10", "\"str\\nings\"",
        "[]", "{}", "[1,2,3]", "{\"a\":1,\"b\":[true,false,null]}",
        "{\"nested\":{\"deep\":{\"deeper\":[[]]}}}",
    };
    for (const char* d : docs) {
        const JsonValue v = json_parse(d);
        const std::string dumped = json_dump(v);
        const JsonValue v2 = json_parse(dumped);
        CHECK(json_dump(v2) == dumped); // stable re-dump
    }
    std::cout << "PASSED\n";
}

static void test_errors() {
    std::cout << "Test: strict error rejection... ";
    const char* bad[] = {
        "", "{", "}", "[", "]", "{\"a\"}", "{\"a\":}", "{a:1}",
        "'single'", "1 2", "tru", "nul", "\"unterminated",
        "{\"a\":1}extra", "[1,]", "{\"a\":1,}", "01",
    };
    for (const char* b : bad) {
        bool threw = false;
        try { (void)json_parse(b); } catch (const std::runtime_error&) { threw = true; }
        if (!threw) {
            std::cerr << "  (accepted malformed input: " << b << ")\n";
            CHECK(false);
        }
    }
    std::cout << "PASSED\n";
}

static void test_builders() {
    std::cout << "Test: builders... ";
    JsonValue obj = json_object();
    json_set(obj, "id", json_str("cmpl-1"));
    json_set(obj, "choices", json_array());
    JsonValue choice = json_object();
    json_set(choice, "index", json_int(0));
    json_set(choice, "finish_reason", json_str("stop"));
    // Build properly:
    JsonValue arr = json_array();
    json_push(arr, choice);
    json_set(obj, "choices", arr);
    const std::string out = json_dump(obj);
    CHECK(out.find("\"id\":\"cmpl-1\"") != std::string::npos);
    CHECK(out.find("\"finish_reason\":\"stop\"") != std::string::npos);
    CHECK(out.find("\"choices\":[{") != std::string::npos);
    // Keys sorted (std::map): id < choices? No — 'c' < 'i', so choices first.
    CHECK(out.find("\"choices\"") < out.find("\"id\""));
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "=== JSON Tests ===\n";
    test_scalars();
    test_string_escapes();
    test_structures();
    test_roundtrip();
    test_errors();
    test_builders();
    std::cout << "=== All JSON tests PASSED ===\n";
    return 0;
}