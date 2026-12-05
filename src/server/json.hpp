#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace neuralix::server {

// Minimal JSON value type + parser + serializer, scoped to what the
// OpenAI-compatible API needs: objects, arrays, strings (with \" \\ \/ \b \f
// \n \r \t \uXXXX escapes incl. surrogate pairs), numbers, true/false/null.
//
// Parser is strict-but-small: no comments, no trailing commas, no NaN/Inf.
// Duplicate object keys: last wins (matches common API behavior).
struct JsonValue;
using JsonObject = std::map<std::string, JsonValue>;
using JsonArray = std::vector<JsonValue>;

enum class JsonType : uint8_t { Null, Bool, Number, String, Array, Object };

struct JsonValue {
    JsonType type = JsonType::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::shared_ptr<JsonArray> arr;
    std::shared_ptr<JsonObject> obj;

    bool is_null() const { return type == JsonType::Null; }
    bool is_bool() const { return type == JsonType::Bool; }
    bool is_number() const { return type == JsonType::Number; }
    bool is_string() const { return type == JsonType::String; }
    bool is_array() const { return type == JsonType::Array; }
    bool is_object() const { return type == JsonType::Object; }

    // Accessors with defaults — never throw on wrong type, return fallback.
    bool as_bool(bool fallback = false) const { return is_bool() ? b : fallback; }
    double as_number(double fallback = 0.0) const { return is_number() ? num : fallback; }
    int as_int(int fallback = 0) const { return is_number() ? static_cast<int>(num) : fallback; }
    const std::string& as_string(const std::string& fallback = empty_str()) const {
        return is_string() ? str : fallback;
    }
    static const std::string& empty_str() {
        static const std::string s;
        return s;
    }
    const JsonArray& as_array() const {
        static const JsonArray empty;
        return is_array() ? *arr : empty;
    }
    const JsonObject& as_object() const {
        static const JsonObject empty;
        return is_object() ? *obj : empty;
    }
    // Object member lookup; nullptr when missing or not an object.
    const JsonValue* find(const std::string& key) const {
        if (!is_object()) return nullptr;
        auto it = obj->find(key);
        return (it != obj->end()) ? &it->second : nullptr;
    }
};

// Parse a complete JSON document. Throws std::runtime_error on malformed
// input (message includes byte offset).
JsonValue json_parse(const std::string& text);

// Serialize to compact JSON (no whitespace). Strings escaped minimally;
// doubles formatted with %.17g then trimmed (round-trip safe).
std::string json_dump(const JsonValue& v);

// Builders (compact, for responses).
JsonValue json_object();
JsonValue json_array();
void json_set(JsonValue& obj, const std::string& key, JsonValue value);
void json_push(JsonValue& arr, JsonValue value);
JsonValue json_str(std::string s);
JsonValue json_num(double n);
JsonValue json_int(int n);
JsonValue json_bool(bool b);
inline JsonValue json_null() { return JsonValue{}; }

} // namespace neuralix::server