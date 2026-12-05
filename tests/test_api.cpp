// API endpoint integration tests (M5.2): OpenAI-compatible routes over real
// sockets against a FAKE backend (deterministic, no model needed).
#include "test_common.hpp"
#include "server/api_server.hpp"
#include "server/json.hpp"
#include "server/http_server.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace neuralix::server;

// --- fake backend: tokens 1000+i, decode "tok<i> " --------------------------
class FakeBackend : public GenerationBackend {
public:
    bool generate(const std::vector<int32_t>& prompt, const GenerationConfig& cfg,
                  const std::function<void(int32_t)>& on_token,
                  GenerationResult* out) override {
        GenerationResult res;
        res.prompt = prompt;
        res.tokens = prompt;
        // Emit min(max_new_tokens, 5) deterministic tokens; stop if a
        // stop token is in the stream (tests exercise early stop).
        const int n = std::min(cfg.max_new_tokens, 5);
        for (int i = 0; i < n; ++i) {
            const int32_t tok = 1000 + i;
            if (cfg.stop_tokens.empty() ||
                std::find(cfg.stop_tokens.begin(), cfg.stop_tokens.end(), tok) ==
                    cfg.stop_tokens.end()) {
                res.generated.push_back(tok);
                res.tokens.push_back(tok);
                if (on_token) on_token(tok);
            } else {
                res.finish = FinishReason::StopToken;
                break;
            }
        }
        if (out) *out = res;
        return true;
    }
    std::vector<uint32_t> encode(const std::string& text) const override {
        // Deterministic: one token per character (code point value).
        std::vector<uint32_t> ids;
        for (unsigned char c : text) ids.push_back(c);
        return ids;
    }
    std::string decode(const std::vector<uint32_t>& ids) const override {
        std::string s;
        for (uint32_t id : ids) s += "tok" + std::to_string(id) + " ";
        return s;
    }
    int32_t eos_id() const override { return 2; } // '\x02' — never emitted
    std::string model_name() const override { return "fake-nx"; }
    uint32_t vocab_size() const override { return 4096; }
};

// --- client helpers (same discipline as test_http_server) --------------------
static int connect_client(uint16_t port) {
    for (int attempt = 0; attempt < 100; ++attempt) {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = inet_addr("127.0.0.1");
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            return fd;
        }
        ::close(fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return -1;
}

static bool send_all(int fd, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

static std::string read_until(int fd, const std::string& term, int timeout_ms = 3000) {
    timeval tv{};
    tv.tv_sec = 0;
    tv.tv_usec = 100 * 1000;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    std::string acc;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(timeout_ms);
    char buf[4096];
    while (std::chrono::steady_clock::now() < deadline) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n > 0) {
            acc.append(buf, static_cast<size_t>(n));
            if (acc.find(term) != std::string::npos) break;
        } else if (n == 0) break;
        else if (errno == EINTR) continue;
    }
    return acc;
}

static std::string http_post(const std::string& path, const std::string& body) {
    const std::string req = "POST " + path + " HTTP/1.1\r\nHost: x\r\n"
                            "Content-Type: application/json\r\nContent-Length: " +
                            std::to_string(body.size()) + "\r\n\r\n" + body;
    const int fd = connect_client(18977);
    if (fd < 0) return "<connect failed>";
    send_all(fd, req);
    const std::string resp = read_until(fd, "\r\n\r\n");
    // For chunked/SSE we need the terminal chunk; callers read more if needed.
    ::close(fd);
    return resp;
}

struct Fixture {
    HttpServer server;
    Metrics metrics;
    std::shared_ptr<FakeBackend> backend = std::make_shared<FakeBackend>();
    Fixture() {
        ServerOptions o;
        o.port = 18977;
        CHECK(server.listen(o));
        register_api_routes(server, backend, metrics);
        CHECK(server.start());
    }
    ~Fixture() { server.stop(); }
};

// --- tests --------------------------------------------------------------------

static void test_health_and_models() {
    std::cout << "Test: /health + /v1/models... ";
    Fixture f;
    const int fd = connect_client(f.server.port());
    CHECK(fd >= 0);
    CHECK(send_all(fd, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n"));
    std::string r = read_until(fd, "ok");
    CHECK(r.find("200 OK") != std::string::npos);
    CHECK(r.find("\"status\":\"ok\"") != std::string::npos);
    CHECK(send_all(fd, "GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n"));
    r = read_until(fd, "fake-nx");
    CHECK(r.find("\"object\":\"list\"") != std::string::npos);
    CHECK(r.find("\"owned_by\":\"neuralix\"") != std::string::npos);
    ::close(fd);
    std::cout << "PASSED\n";
}

static void test_chat_buffered() {
    std::cout << "Test: chat/completions buffered... ";
    Fixture f;
    const std::string body =
        "{\"model\":\"fake-nx\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
        "\"max_tokens\":5}";
    const std::string resp = http_post("/v1/chat/completions", body);
    CHECK(resp.find("200 OK") != std::string::npos);
    CHECK(resp.find("\"object\":\"chat.completion\"") != std::string::npos);
    CHECK(resp.find("\"role\":\"assistant\"") != std::string::npos);
    // Fake decode of tokens 1000..1004 -> "tok1000 tok1001 ... "
    CHECK(resp.find("tok1000") != std::string::npos);
    CHECK(resp.find("tok1004") != std::string::npos);
    CHECK(resp.find("\"finish_reason\":\"length\"") != std::string::npos);
    CHECK(resp.find("\"prompt_tokens\":") != std::string::npos);
    CHECK(resp.find("\"completion_tokens\":5") != std::string::npos);
    CHECK(f.metrics.requests_total.load() == 1);
    CHECK(f.metrics.tokens_generated.load() == 5);
    std::cout << "PASSED\n";
}

static void test_chat_sse() {
    std::cout << "Test: chat/completions SSE streaming... ";
    Fixture f;
    const std::string body =
        "{\"model\":\"fake-nx\",\"stream\":true,\"max_tokens\":3,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    const int fd = connect_client(f.server.port());
    CHECK(fd >= 0);
    const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                            "Content-Type: application/json\r\nContent-Length: " +
                            std::to_string(body.size()) + "\r\n\r\n" + body;
    CHECK(send_all(fd, req));
    // Wait for the [DONE] marker (unambiguous; "0\r\n\r\n" could match
    // inside headers of a mis-framed response).
    const std::string resp = read_until(fd, "data: [DONE]");
    CHECK(resp.find("text/event-stream") != std::string::npos);
    CHECK(resp.find("\"object\":\"chat.completion.chunk\"") != std::string::npos);
    CHECK(resp.find("\"finish_reason\":\"length\"") != std::string::npos);
    CHECK(resp.find("data: [DONE]") != std::string::npos);

    // Deltas are FRAGMENTED by design: the stream parser retains a
    // partial-tag window across feeds, so "tok1000" arrives split across
    // chunks (OpenAI clients concatenate deltas). Reassemble and verify.
    std::string content;
    bool saw_finish = false;
    size_t pos = 0;
    while ((pos = resp.find("data: ", pos)) != std::string::npos) {
        const size_t start = pos + 6;
        const size_t end = resp.find('\n', start);
        if (end == std::string::npos) break;
        const std::string payload = resp.substr(start, end - start);
        pos = end;
        if (payload == "[DONE]") continue;
        const JsonValue chunk = json_parse(payload); // throws on malformed
        const JsonArray& choices = chunk.find("choices")->as_array();
        CHECK(choices.size() == 1);
        const JsonValue* fr = choices[0].find("finish_reason");
        if (fr && fr->is_string()) saw_finish = true;
        const JsonValue* delta = choices[0].find("delta");
        if (delta && delta->find("content")) {
            content += delta->find("content")->as_string();
        }
    }
    CHECK(saw_finish);
    // Fake decode of tokens 1000..1002 -> "tok1000 tok1001 tok1002 "
    CHECK(content == "tok1000 tok1001 tok1002 ");
    CHECK(f.metrics.sse_streams.load() == 1);
    ::close(fd);
    std::cout << "PASSED\n";
}

static void test_bad_requests() {
    std::cout << "Test: 400 on malformed requests... ";
    Fixture f;
    { // invalid JSON
        const std::string resp = http_post("/v1/chat/completions", "{not json");
        CHECK(resp.find("400") != std::string::npos);
        CHECK(resp.find("invalid_request_error") != std::string::npos);
    }
    { // missing messages
        const std::string resp = http_post("/v1/chat/completions", "{\"model\":\"x\"}");
        CHECK(resp.find("400") != std::string::npos);
        CHECK(resp.find("messages") != std::string::npos);
    }
    { // max_tokens out of range
        const std::string resp = http_post("/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"max_tokens\":0}");
        CHECK(resp.find("400") != std::string::npos);
    }
    { // unknown route
        const int fd = connect_client(f.server.port());
        CHECK(send_all(fd, "GET /v1/nope HTTP/1.1\r\nHost: x\r\n\r\n"));
        CHECK(read_until(fd, "not found").find("404") != std::string::npos);
        ::close(fd);
    }
    std::cout << "PASSED\n";
}

static void test_raw_completions() {
    std::cout << "Test: /v1/completions... ";
    Fixture f;
    const std::string body = "{\"prompt\":\"abc\",\"max_tokens\":4}";
    const std::string resp = http_post("/v1/completions", body);
    CHECK(resp.find("200 OK") != std::string::npos);
    CHECK(resp.find("\"object\":\"text_completion\"") != std::string::npos);
    CHECK(resp.find("tok1000") != std::string::npos);
    CHECK(resp.find("tok1003") != std::string::npos);
    std::cout << "PASSED\n";
}

static void test_metrics() {
    std::cout << "Test: /metrics... ";
    Fixture f;
    const int fd = connect_client(f.server.port());
    CHECK(fd >= 0);
    CHECK(send_all(fd, "GET /metrics HTTP/1.1\r\nHost: x\r\n\r\n"));
    const std::string r = read_until(fd, "uptime_s");
    CHECK(r.find("requests_total") != std::string::npos);
    CHECK(r.find("tokens_generated") != std::string::npos);
    ::close(fd);
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "=== API Endpoint Tests ===\n";
    test_health_and_models();
    test_chat_buffered();
    test_chat_sse();
    test_bad_requests();
    test_raw_completions();
    test_metrics();
    std::cout << "=== All API tests PASSED ===\n";
    return 0;
}