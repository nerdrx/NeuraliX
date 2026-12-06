#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace neuralix::server {

// ---------------------------------------------------------------------------
// HTTP/1.1 request parsing (incremental, TCP-segment safe).
//
// Feed arbitrary byte chunks; the parser advances only on complete units
// (same hold-without-advance discipline as the chat stream parser):
//   1. request line   "METHOD SP target SP HTTP/1.x CRLF"
//   2. headers        "Name: value CRLF" until a bare CRLF
//   3. body           Content-Length bytes (absent/0 -> empty body)
// Chunked *request* bodies are NOT supported (inference APIs post
// Content-Length); anything chunked returns Bad so the caller can 400/501.
// ---------------------------------------------------------------------------

struct HttpRequest {
    std::string method;
    std::string target;   // raw request target (path?query)
    std::string path;     // path component
    std::string query;    // query component (no '?'), empty if none
    std::string version = "HTTP/1.1";
    // Transport metadata (M5.8): stamped by HttpServer from getpeername,
    // e.g. "127.0.0.1:54321". Empty when the parser is used standalone.
    std::string peer;
    // Header names lower-cased on store; repeated headers allowed.
    std::multimap<std::string, std::string> headers;
    std::string body;

    std::string header(const std::string& lower_name) const {
        auto it = headers.find(lower_name);
        return (it != headers.end()) ? it->second : std::string();
    }
    // Content-Length as integer; 0 when absent. -1 on malformed value.
    int64_t content_length() const {
        const std::string v = header("content-length");
        if (v.empty()) return 0;
        int64_t n = 0;
        for (char c : v) {
            if (c < '0' || c > '9') return -1;
            n = n * 10 + (c - '0');
            if (n > (int64_t(1) << 31)) return -1; // sanity cap
        }
        return n;
    }
};

enum class ParseStatus : uint8_t {
    NeedMore = 0, // incomplete data; feed more
    Ok,           // one full request parsed
    Bad,          // malformed — respond 400 and close
};

class HttpRequestParser {
public:
    // Consume a chunk of the stream. Returns status after this chunk.
    // After Ok, call take_request() and the parser resets for the next
    // keep-alive request on the same connection.
    ParseStatus feed(const char* data, size_t n);
    void reset() { stage_ = Stage::RequestLine; buf_.clear(); req_ = HttpRequest{}; }

    const HttpRequest& request() const { return req_; }
    HttpRequest take_request() { HttpRequest r = req_; reset(); return r; }

private:
    enum class Stage : uint8_t { RequestLine, Headers, Body };
    Stage stage_ = Stage::RequestLine;
    std::string buf_; // unconsumed bytes
    HttpRequest req_;
    int64_t body_needed_ = 0;
};

// ---------------------------------------------------------------------------
// Response building (pure functions — fully unit-testable).
// ---------------------------------------------------------------------------

struct HttpResponse {
    int status = 200;
    std::multimap<std::string, std::string> headers; // lower-case names
    std::string body;

    void set(const std::string& name, const std::string& value) {
        headers.insert({name, value});
    }
};

// Serialize a complete response with Content-Length (buffered, non-streaming).
// keep_alive selects the Connection header.
std::string serialize_response(const HttpResponse& res, bool keep_alive);

// Reason phrase for the status codes we emit (404/400/500/501/200...).
std::string status_reason(int code);

// ---------------------------------------------------------------------------
// SSE framing (chunked transfer encoding, text/event-stream).
// ---------------------------------------------------------------------------

// One HTTP chunk frame: "<hex-len>\r\n<payload>\r\n".
std::string http_chunk(std::string_view payload);

// Terminal zero-length chunk + CRLF (end of chunked body).
std::string http_chunked_end();

// An SSE event frame: "event: <name>\ndata: <payload>\n\n" (data may be
// multi-line; each line gets its own "data: " prefix per spec).
std::string sse_event(std::string_view payload, std::string_view event_name = "");

// Headers to open an SSE response (chunked streaming, no caching, keep-alive).
std::multimap<std::string, std::string> sse_headers();

} // namespace neuralix::server