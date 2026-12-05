#pragma once

#include "server/http.hpp"

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace neuralix::server {

// Streaming responder: an SSE handler writes events through this instead of
// returning a buffered response. start_streaming() sends headers + opens the
// chunked body; write_event() sends one SSE event; finish() closes the body.
// The handler returns after finish() (or on destruction).
class SseStream {
public:
    explicit SseStream(int conn_fd) : fd_(conn_fd) {}

    // Send response headers (chunked transfer-encoding) + first flush.
    // Returns false on write error (client gone).
    bool start();
    // Send one SSE event as a chunk. `event_name` optional ("message" default
    // is implied by SSE when absent).
    bool write_event(std::string_view payload,
                     std::string_view event_name = "");
    // Send the terminal chunk and flush. Idempotent.
    bool finish();
    bool open() const { return open_; }

private:
    bool write_all(const std::string& data);
    int fd_;
    bool open_ = false;
    bool finished_ = false;
    std::string out_buf_; // pending bytes not yet flushed
};

// Handler return contract:
//   - buffered: fill res, return status code
//   - streaming: call sse.start(), write events, sse.finish(); return 200
using HttpHandler = std::function<int(const HttpRequest&, HttpResponse&, SseStream&)>;

struct ServerOptions {
    int port = 8080;
    int backlog = 64;
    int max_connections = 128;
    bool verbose = false; // log requests to stderr
};

// Minimal epoll-based HTTP/1.1 server (single thread, level-triggered).
//
// Threading model: the server owns its event loop. start() spawns a thread
// running run(); stop() wakes the loop (self-pipe) and joins. Handlers run
// on the server thread — long generations block other connections, which is
// fine for the M5 CPU reference (the M6 GPU path adds a worker pool).
//
// Connection lifecycle: read -> parse (incremental) -> dispatch -> write
// response (buffered) or stream (SSE) -> keep-alive or close.
class HttpServer {
public:
    HttpServer();
    ~HttpServer();

    void route(const std::string& method, const std::string& path,
               HttpHandler handler);

    // Bind+listen. Returns false on socket/epoll failure.
    bool listen(const ServerOptions& opts);

    // Run the event loop (blocks). Called automatically by start().
    void run();
    // Start the server on a background thread. Returns false if not listening.
    bool start();
    // Signal the loop to stop and join the thread.
    void stop();

    bool running() const { return running_.load(std::memory_order_relaxed); }
    int port() const { return port_; }

private:
    struct Connection;
    void on_readable(int fd);
    void on_writable(int fd);
    void close_connection(int fd);
    void dispatch(Connection& c, const HttpRequest& req);
    int epoll_fd_ = -1;
    int listen_fd_ = -1;
    int self_pipe_[2] = {-1, -1};
    int port_ = 0;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::unordered_map<int, std::unique_ptr<Connection>> conns_;
    std::unordered_map<std::string, HttpHandler> routes_; // "METHOD path"
    ServerOptions opts_;
    std::thread thread_;
};

} // namespace neuralix::server