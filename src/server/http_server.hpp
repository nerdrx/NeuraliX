#pragma once

#include "server/http.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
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
    // Handler worker threads. The event loop never runs handlers, so slow
    // requests (e.g. a 30-minute generation) cannot block the dashboard or
    // other connections. Model execution itself is serialized downstream
    // (RealBackend mutex) until M6 adds per-worker executors.
    int workers = 4;
    bool verbose = false; // log requests to stderr
};

// Epoll-based HTTP/1.1 server with a handler worker pool.
//
// Threading model: one event-loop thread owns accept/read/epoll; N worker
// threads own handler execution + response writes. A fully parsed request
// is handed to the queue; its fd is paused (epoll events = 0) while a worker
// owns it. On completion the worker wakes the loop (self-pipe byte 2), which
// re-arms EPOLLIN for keep-alive. stop() wakes the loop (byte 1), joins it,
// then drains/stops the workers.
//
// Handler writes use poll(POLLOUT) retry (30 s) instead of treating EAGAIN
// as "client gone" — only a real hangup/error/timeout cancels.
//
// Connection lifecycle: read -> parse (incremental) -> hand off -> worker
// writes response (buffered) or streams (SSE) -> loop re-arms -> keep-alive.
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
    struct Job {
        Connection* conn; // owned by conns_ (stable address; never closed while busy)
        HttpRequest req;
    };
    void on_readable(int fd);
    void on_writable(int fd);
    void close_connection(int fd);
    void run_job(Job& job);       // worker side: handler + response write
    void worker_main();           // worker thread entry
    void signal_wakeup();         // byte -> self-pipe (loop re-arms conns)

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

    // Handler queue (loop produces, workers consume).
    std::mutex job_mtx_;
    std::condition_variable job_cv_;
    std::deque<Job> jobs_;
    std::vector<std::thread> worker_threads_;
    std::atomic<bool> workers_stopping_{false};
};

} // namespace neuralix::server