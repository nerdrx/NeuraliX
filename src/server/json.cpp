#include "server/json.hpp"

#include <cctype>
#include <cmath>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <sstream>

namespace neuralix::server {

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

namespace {

struct Parser {
    const std::string& s;
    size_t i = 0;
    explicit Parser(const std::string& text) : s(text) {}

    [[noreturn]] void fail(const std::string& msg) const {
        throw std::runtime_error("json_parse: " + msg + " at byte " +
                                 std::to_string(i));
    }
    char peek() const {
        if (i >= s.size()) fail("unexpected end of input");
        return s[i];
    }
    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' ||
                                s[i] == '\r')) {
            ++i;
        }
    }
    void expect(char c) {
        ws();
        if (i >= s.size() || s[i] != c) fail(std::string("expected '") + c + "'");
        ++i;
    }
    bool literal(const char* lit) {
        const size_t n = std::strlen(lit);
        if (s.compare(i, n, lit) == 0) { i += n; return true; }
        return false;
    }

    JsonValue parse_value() {
        ws();
        const char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') { JsonValue v; v.type = JsonType::String; v.str = parse_string(); return v; }
        if (c == 't') { if (literal("true")) return bool_val(true); fail("invalid literal"); }
        if (c == 'f') { if (literal("false")) return bool_val(false); fail("invalid literal"); }
        if (c == 'n') { if (literal("null")) return JsonValue{}; fail("invalid literal"); }
        return parse_number();
    }

    JsonValue parse_object() {
        expect('{');
        JsonValue v; v.type = JsonType::Object; v.obj = std::make_shared<JsonObject>();
        ws();
        if (peek() == '}') { ++i; return v; }
        for (;;) {
            ws();
            if (peek() != '"') fail("expected string key");
            const std::string key = parse_string();
            expect(':');
            (*v.obj)[key] = parse_value(); // last duplicate wins
            ws();
            const char c = peek();
            if (c == ',') { ++i; continue; }
            if (c == '}') { ++i; return v; }
            fail("expected ',' or '}'");
        }
    }

    JsonValue parse_array() {
        expect('[');
        JsonValue v; v.type = JsonType::Array; v.arr = std::make_shared<JsonArray>();
        ws();
        if (peek() == ']') { ++i; return v; }
        for (;;) {
            v.arr->push_back(parse_value());
            ws();
            const char c = peek();
            if (c == ',') { ++i; continue; }
            if (c == ']') { ++i; return v; }
            fail("expected ',' or ']'");
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    uint32_t parse_hex4() {
        if (i + 4 > s.size()) fail("truncated \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else fail("invalid \\u escape");
        }
        return v;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        for (;;) {
            if (i >= s.size()) fail("unterminated string");
            const char c = s[i++];
            if (c == '"') return out;
            if (c != '\\') { out += c; continue; }
            if (i >= s.size()) fail("unterminated escape");
            const char e = s[i++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = parse_hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF &&
                        i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        const size_t save = i;
                        i += 2;
                        const uint32_t lo = parse_hex4();
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else {
                            i = save; // lone surrogate: encode as-is
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("invalid escape character");
            }
        }
    }

    JsonValue parse_number() {
        const size_t start = i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
        bool digits = false;
        // Strict JSON: no leading zeros ("01", "-01" invalid; "0", "0.5" ok).
        if (i < s.size() && s[i] == '0') {
            ++i;
            digits = true;
            if (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
                fail("leading zero in number");
            }
        }
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) { ++i; digits = true; }
        if (i < s.size() && s[i] == '.') {
            ++i;
            while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) { ++i; digits = true; }
        }
        if (digits && i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
            while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
        }
        if (!digits) fail("invalid number");
        JsonValue v;
        v.type = JsonType::Number;
        v.num = std::strtod(s.substr(start, i - start).c_str(), nullptr);
        return v;
    }

    static JsonValue bool_val(bool b) { JsonValue v; v.type = JsonType::Bool; v.b = b; return v; }
};

void dump_string(const std::string& in, std::string& out) {
    out += '"';
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c); // UTF-8 passes through
                }
        }
    }
    out += '"';
}

void dump(const JsonValue& v, std::string& out) {
    switch (v.type) {
        case JsonType::Null: out += "null"; break;
        case JsonType::Bool: out += v.b ? "true" : "false"; break;
        case JsonType::Number: {
            if (std::isfinite(v.num)) {
                char buf[40];
                std::snprintf(buf, sizeof(buf), "%.17g", v.num);
                out += buf;
            } else {
                out += "0"; // JSON has no NaN/Inf
            }
            break;
        }
        case JsonType::String: dump_string(v.str, out); break;
        case JsonType::Array: {
            out += '[';
            for (size_t i = 0; i < v.as_array().size(); ++i) {
                if (i) out += ',';
                dump(v.as_array()[i], out);
            }
            out += ']';
            break;
        }
        case JsonType::Object: {
            out += '{';
            bool first = true;
            for (const auto& [k, val] : v.as_object()) {
                if (!first) out += ',';
                first = false;
                dump_string(k, out);
                out += ':';
                dump(val, out);
            }
            out += '}';
            break;
        }
    }
}

} // namespace

JsonValue json_parse(const std::string& text) {
    Parser p(text);
    JsonValue v = p.parse_value();
    p.ws();
    if (p.i != text.size()) p.fail("trailing characters");
    return v;
}

std::string json_dump(const JsonValue& v) {
    std::string out;
    dump(v, out);
    return out;
}

JsonValue json_object() {
    JsonValue v; v.type = JsonType::Object; v.obj = std::make_shared<JsonObject>();
    return v;
}
JsonValue json_array() {
    JsonValue v; v.type = JsonType::Array; v.arr = std::make_shared<JsonArray>();
    return v;
}
void json_set(JsonValue& obj, const std::string& key, JsonValue value) {
    if (!obj.is_object()) obj = json_object();
    (*obj.obj)[key] = std::move(value);
}
void json_push(JsonValue& arr, JsonValue value) {
    if (!arr.is_array()) arr = json_array();
    arr.arr->push_back(std::move(value));
}
JsonValue json_str(std::string s) {
    JsonValue v; v.type = JsonType::String; v.str = std::move(s); return v;
}
JsonValue json_num(double n) {
    JsonValue v; v.type = JsonType::Number; v.num = n; return v;
}
JsonValue json_int(int n) { return json_num(static_cast<double>(n)); }
JsonValue json_bool(bool b) {
    JsonValue v; v.type = JsonType::Bool; v.b = b; return v;
}

} // namespace neuralix::server