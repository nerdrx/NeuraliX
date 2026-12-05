// HTTP protocol tests (M5.1): incremental parser at adversarial chunk
// boundaries, response serialization, SSE framing. Pure functions — no
// sockets involved.
#include "test_common.hpp"
#include "server/http.hpp"

#include <cstring>
#include <string>
#include <vector>

using namespace neuralix::server;

static const std::string BODY = "{\"model\":\"nx\"}";
static const std::string SIMPLE_REQ =
    "POST /v1/chat/completions HTTP/1.1\r\n"
    "Host: localhost\r\n"
    "Content-Type: application/json\r\n"
    "Content-Length: " + std::to_string(BODY.size()) + "\r\n"
    "\r\n" + BODY;

// Feed the request one byte at a time; must only report Ok after the last.
static void test_parser_byte_by_byte() {
    std::cout << "Test: parser byte-by-byte feed... ";
    HttpRequestParser p;
    const std::string s(SIMPLE_REQ);
    for (size_t i = 0; i < s.size(); ++i) {
        const ParseStatus st = p.feed(s.data() + i, 1);
        if (i + 1 < s.size()) {
            CHECK(st == ParseStatus::NeedMore);
        } else {
            CHECK(st == ParseStatus::Ok);
        }
    }
    const HttpRequest& r = p.request();
    CHECK(r.method == "POST");
    CHECK(r.path == "/v1/chat/completions");
    CHECK(r.version == "HTTP/1.1");
    CHECK(r.header("content-type") == "application/json");
    CHECK(r.content_length() == (int64_t)BODY.size());
    CHECK(r.body.size() == BODY.size());
    std::cout << "PASSED\n";
}

// Split at every possible boundary point (headers/body seam included).
static void test_parser_all_split_points() {
    std::cout << "Test: parser all split points... ";
    const std::string s(SIMPLE_REQ);
    for (size_t split = 1; split < s.size(); ++split) {
        HttpRequestParser p;
        const ParseStatus a = p.feed(s.data(), split);
        const ParseStatus b = p.feed(s.data() + split, s.size() - split);
        CHECK(a != ParseStatus::Ok); // Ok only after full body
        CHECK(b == ParseStatus::Ok);
        CHECK(p.request().body.size() == BODY.size());
    }
    std::cout << "PASSED\n";
}

static void test_parser_keepalive_sequence() {
    std::cout << "Test: parser keep-alive sequence... ";
    HttpRequestParser p;
    const std::string two = std::string(SIMPLE_REQ) + SIMPLE_REQ;
    // Feed one byte short of request 1 -> incomplete; then complete it.
    CHECK(p.feed(two.data(), two.size() / 2 - 1) == ParseStatus::NeedMore);
    CHECK(p.feed(two.data() + two.size() / 2 - 1, 1) == ParseStatus::Ok);
    CHECK(p.request().path == "/v1/chat/completions");
    // Second request on the same connection: feed again, must parse Ok.
    CHECK(p.feed(two.data(), two.size()) == ParseStatus::Ok);
    CHECK(p.request().body.size() == BODY.size());
    // reset() starts a fresh connection cleanly.
    p.reset();
    CHECK(p.feed(SIMPLE_REQ.data(), SIMPLE_REQ.size()) == ParseStatus::Ok);
    std::cout << "PASSED\n";
}

static void test_parser_malformed() {
    std::cout << "Test: parser rejects malformed... ";
    { // bad version
        HttpRequestParser p;
        const char* bad = "GET / HTTP/9.9\r\n\r\n";
        CHECK(p.feed(bad, strlen(bad)) == ParseStatus::Bad);
    }
    { // missing version field
        HttpRequestParser p;
        const char* bad = "GET /\r\n\r\n";
        CHECK(p.feed(bad, strlen(bad)) == ParseStatus::Bad);
    }
    { // negative-length guard: non-digit content-length
        HttpRequestParser p;
        const char* bad =
            "GET / HTTP/1.1\r\nContent-Length: 12x\r\n\r\n";
        CHECK(p.feed(bad, strlen(bad)) == ParseStatus::Bad);
    }
    { // chunked transfer-encoding rejected
        HttpRequestParser p;
        const char* bad =
            "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
        CHECK(p.feed(bad, strlen(bad)) == ParseStatus::Bad);
    }
    { // obs-fold rejected
        HttpRequestParser p;
        const char* bad =
            "GET / HTTP/1.1\r\nX-A: 1\r\n  folded\r\n\r\n";
        CHECK(p.feed(bad, strlen(bad)) == ParseStatus::Bad);
    }
    std::cout << "PASSED\n";
}

static void test_query_split() {
    std::cout << "Test: query string split... ";
    HttpRequestParser p;
    const char* req = "GET /v1/models?verbose=1 HTTP/1.1\r\n\r\n";
    CHECK(p.feed(req, strlen(req)) == ParseStatus::Ok);
    CHECK(p.request().path == "/v1/models");
    CHECK(p.request().query == "verbose=1");
    std::cout << "PASSED\n";
}

static void test_response_serialization() {
    std::cout << "Test: response serialization... ";
    HttpResponse res;
    res.status = 200;
    res.set("content-type", "application/json");
    res.body = "{\"ok\":true}";
    const std::string out = serialize_response(res, true);
    CHECK(out.find("HTTP/1.1 200 OK\r\n") == 0);
    CHECK(out.find("content-type: application/json\r\n") != std::string::npos);
    CHECK(out.find("Content-Length: 11\r\n") != std::string::npos);
    CHECK(out.find("Connection: keep-alive\r\n") != std::string::npos);
    CHECK(out.find("\r\n\r\n{\"ok\":true}") != std::string::npos);

    const std::string closed = serialize_response(res, false);
    CHECK(closed.find("Connection: close\r\n") != std::string::npos);
    std::cout << "PASSED\n";
}

static void test_sse_framing() {
    std::cout << "Test: SSE framing... ";
    CHECK(http_chunk("abc") == "3\r\nabc\r\n");
    CHECK(http_chunk("") == "0\r\n\r\n"); // frame terminator always present
    CHECK(http_chunked_end() == "0\r\n\r\n");

    const std::string ev = sse_event("hello");
    CHECK(ev == "data: hello\n\n");
    const std::string ev2 = sse_event("hello", "done");
    CHECK(ev2 == "event: done\ndata: hello\n\n");
    const std::string multi = sse_event("a\nb");
    CHECK(multi == "data: a\ndata: b\n\n");
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "=== HTTP Protocol Tests ===\n";
    test_parser_byte_by_byte();
    test_parser_all_split_points();
    test_parser_keepalive_sequence();
    test_parser_malformed();
    test_query_split();
    test_response_serialization();
    test_sse_framing();
    std::cout << "=== All HTTP tests PASSED ===\n";
    return 0;
}