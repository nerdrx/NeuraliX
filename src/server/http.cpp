#include "server/http.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <sstream>

namespace neuralix::server {

// ---------------------------------------------------------------------------
// Request parser
// ---------------------------------------------------------------------------

namespace {

// Find "\r\n" in [pos, end); returns npos if absent.
size_t find_crlf(const std::string& s, size_t pos) {
    if (pos + 1 >= s.size()) return std::string::npos;
    for (size_t i = pos; i + 1 < s.size(); ++i) {
        if (s[i] == '\r' && s[i + 1] == '\n') return i;
    }
    return std::string::npos;
}

std::string to_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

// Split "a:b" -> ("a","b"), trimming one optional leading space from value.
void split_header(const std::string& line, std::string& name, std::string& value) {
    const size_t colon = line.find(':');
    if (colon == std::string::npos) {
        name = line;
        value.clear();
        return;
    }
    name = to_lower(std::string_view(line).substr(0, colon));
    size_t vstart = colon + 1;
    while (vstart < line.size() && line[vstart] == ' ') ++vstart;
    value = line.substr(vstart);
}

} // namespace

ParseStatus HttpRequestParser::feed(const char* data, size_t n) {
    buf_.append(data, n);

    for (;;) {
        if (stage_ == Stage::RequestLine) {
            const size_t eol = find_crlf(buf_, 0);
            if (eol == std::string::npos) return ParseStatus::NeedMore;
            const std::string line = buf_.substr(0, eol);
            buf_.erase(0, eol + 2);

            // METHOD SP target SP version
            const size_t sp1 = line.find(' ');
            if (sp1 == std::string::npos || sp1 == 0) return ParseStatus::Bad;
            const size_t sp2 = line.find(' ', sp1 + 1);
            if (sp2 == std::string::npos || sp2 == sp1 + 1) {
                return ParseStatus::Bad;
            }
            req_.method = line.substr(0, sp1);
            req_.target = line.substr(sp1 + 1, sp2 - sp1 - 1);
            req_.version = line.substr(sp2 + 1);
            if (req_.version != "HTTP/1.0" && req_.version != "HTTP/1.1") {
                return ParseStatus::Bad;
            }
            // Split path?query
            const size_t q = req_.target.find('?');
            if (q == std::string::npos) {
                req_.path = req_.target;
                req_.query.clear();
            } else {
                req_.path = req_.target.substr(0, q);
                req_.query = req_.target.substr(q + 1);
            }
            stage_ = Stage::Headers;
            // fallthrough to header loop below

        } else if (stage_ == Stage::Headers) {
            // Consume complete header lines.
            for (;;) {
                const size_t eol = find_crlf(buf_, 0);
                if (eol == std::string::npos) break; // need more data
                const std::string line = buf_.substr(0, eol);
                buf_.erase(0, eol + 2);
                if (line.empty()) {
                    // End of headers.
                    const int64_t clen = req_.content_length();
                    if (clen < 0) return ParseStatus::Bad;
                    // Reject chunked request bodies (unsupported here).
                    if (to_lower(req_.header("transfer-encoding"))
                            .find("chunked") != std::string::npos) {
                        return ParseStatus::Bad;
                    }
                    body_needed_ = clen;
                    req_.body.clear();
                    req_.body.reserve(static_cast<size_t>(std::max<int64_t>(0, clen)));
                    stage_ = Stage::Body;
                    break;
                }
                // Obs-fold (continuation lines) rejected as Bad — our APIs
                // never emit them; being strict avoids request smuggling.
                if (line[0] == ' ' || line[0] == '\t') return ParseStatus::Bad;
                std::string name, value;
                split_header(line, name, value);
                req_.headers.emplace(std::move(name), std::move(value));
            }
            if (stage_ != Stage::Body) return ParseStatus::NeedMore;
            // fallthrough to body handling

        } else { // Stage::Body
            if (buf_.size() >= static_cast<size_t>(body_needed_)) {
                req_.body = buf_.substr(0, static_cast<size_t>(body_needed_));
                buf_.erase(0, static_cast<size_t>(body_needed_));
                stage_ = Stage::RequestLine;
                return ParseStatus::Ok;
            }
            return ParseStatus::NeedMore;
        }
    }
}

// ---------------------------------------------------------------------------
// Response serialization
// ---------------------------------------------------------------------------

std::string status_reason(int code) {
    switch (code) {
        case 200: return "OK";
        case 201: return "Created";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default:  return "Unknown";
    }
}

std::string serialize_response(const HttpResponse& res, bool keep_alive) {
    std::ostringstream out;
    out << "HTTP/1.1 " << res.status << " " << status_reason(res.status) << "\r\n";
    // Caller headers first (content-type, etc.), then our framing headers.
    for (const auto& [k, v] : res.headers) {
        out << k << ": " << v << "\r\n";
    }
    out << "Content-Length: " << res.body.size() << "\r\n";
    out << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n";
    out << "\r\n";
    out << res.body;
    return out.str();
}

// ---------------------------------------------------------------------------
// SSE framing
// ---------------------------------------------------------------------------

std::string http_chunk(std::string_view payload) {
    std::ostringstream out;
    out << std::hex << payload.size() << "\r\n";
    out << payload << "\r\n";
    return out.str();
}

std::string http_chunked_end() {
    return "0\r\n\r\n";
}

std::string sse_event(std::string_view payload, std::string_view event_name) {
    std::string out;
    if (!event_name.empty()) {
        out += "event: ";
        out += event_name;
        out += "\n";
    }
    // Multi-line payloads: one "data: " prefix per line (spec).
    size_t start = 0;
    while (start <= payload.size()) {
        size_t nl = payload.find('\n', start);
        if (nl == std::string::npos) {
            out += "data: ";
            out.append(payload.substr(start));
            out += "\n";
            break;
        }
        out += "data: ";
        out.append(payload.substr(start, nl - start));
        out += "\n";
        start = nl + 1;
        if (start == payload.size()) { // trailing newline -> emit empty line
            out += "data: \n";
        }
    }
    out += "\n";
    return out;
}

std::multimap<std::string, std::string> sse_headers() {
    std::multimap<std::string, std::string> h;
    h.emplace("content-type", "text/event-stream");
    h.emplace("cache-control", "no-cache");
    return h;
}

} // namespace neuralix::server