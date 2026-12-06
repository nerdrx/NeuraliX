#include "server/http_server.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <fcntl.h>
#include <poll.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <unistd.h>

#include <cstring>
#include <iostream>

namespace neuralix::server {

namespace {
constexpr size_t kMaxRequestBytes = 32u * 1024u * 1024u; // 32 MB body cap
constexpr int kMaxEvents = 64;
// Worker-side writes: how long to wait for POLLOUT before declaring the
// client gone. Long (generations can pause between tokens for minutes on
// cold dequant); a real hangup surfaces via POLLERR/POLLHUP immediately.
constexpr int kWriteTimeoutMs = 120'000;

// Write everything, retrying EAGAIN via poll(POLLOUT). Returns false only on
// a real error/hangup/timeout — never on transient backpressure.
bool write_all_blocking(int fd, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n > 0) {
            off += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd pfd{fd, POLLOUT, 0};
            const int pr = ::poll(&pfd, 1, kWriteTimeoutMs);
            if (pr > 0 && (pfd.revents & (POLLOUT | POLLERR | POLLHUP))) {
                if (pfd.revents & (POLLERR | POLLHUP)) return false;
                continue; // writable again
            }
            return false; // timeout or poll error: treat as gone
        }
        return false; // real error (EPIPE etc.)
    }
    return true;
}
} // namespace

// ---------------------------------------------------------------------------
// SseStream
// ---------------------------------------------------------------------------

bool SseStream::write_all(const std::string& data) {
    // poll-retry writer: SSE handlers run on worker threads against a
    // non-blocking fd, so EAGAIN is backpressure, not "client gone".
    return write_all_blocking(fd_, data);
}

bool SseStream::start() {
    if (open_) return true;
    // NOTE: built by hand — serialize_response() always emits Content-Length,
    // which is invalid alongside Transfer-Encoding: chunked (and made test
    // terminators ambiguous). Chunked SSE responses must NOT carry it.
    std::string head = "HTTP/1.1 200 OK\r\n";
    for (const auto& [k, v] : sse_headers()) {
        head += k + ": " + v + "\r\n";
    }
    head += "transfer-encoding: chunked\r\n";
    head += "connection: keep-alive\r\n";
    head += "\r\n";
    open_ = write_all(head);
    return open_;
}

bool SseStream::write_event(std::string_view payload,
                            std::string_view event_name) {
    if (!open_) return false;
    return write_all(http_chunk(sse_event(payload, event_name)));
}

bool SseStream::finish() {
    if (!open_ || finished_) return finished_;
    finished_ = write_all(http_chunked_end());
    return finished_;
}

// ---------------------------------------------------------------------------
// HttpServer
// ---------------------------------------------------------------------------

struct HttpServer::Connection {
    int fd = -1;
    HttpRequestParser parser;
    std::string out_buf;          // pending response bytes (400 path only)
    bool want_write = false;      // EPOLLOUT registered (400 path only)
    bool close_after_write = false;
    // Handoff state: busy while a worker owns the fd; handed_off means the
    // loop paused it (epoll events=0) and must re-arm EPOLLIN on completion.
    std::atomic<bool> busy{false};
    std::atomic<bool> handed_off{false};
    std::atomic<bool> close_after{false}; // worker asked the loop to close
};

HttpServer::HttpServer() {
    // Ignore SIGPIPE: writes to closed sockets return EPIPE instead of killing.
    std::signal(SIGPIPE, SIG_IGN);
}

HttpServer::~HttpServer() {
    stop();
    if (epoll_fd_ >= 0) ::close(epoll_fd_);
    if (listen_fd_ >= 0) ::close(listen_fd_);
    if (self_pipe_[0] >= 0) ::close(self_pipe_[0]);
    if (self_pipe_[1] >= 0) ::close(self_pipe_[1]);
}

void HttpServer::route(const std::string& method, const std::string& path,
                       HttpHandler handler) {
    routes_[method + " " + path] = std::move(handler);
}

bool HttpServer::listen(const ServerOptions& opts) {
    opts_ = opts;
    port_ = opts.port;

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    if (listen_fd_ < 0) return false;

    int one = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(static_cast<uint16_t>(opts.port));
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        return false;
    }
    if (::listen(listen_fd_, opts.backlog) < 0) return false;

    epoll_fd_ = ::epoll_create1(EPOLL_CLOEXEC);
    if (epoll_fd_ < 0) return false;

    if (::pipe2(self_pipe_, O_NONBLOCK | O_CLOEXEC) < 0) return false;

    epoll_event ev{};
    ev.events = EPOLLIN;
    ev.data.fd = listen_fd_;
    if (::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, listen_fd_, &ev) < 0) return false;
    ev.data.fd = self_pipe_[0];
    if (::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, self_pipe_[0], &ev) < 0) return false;
    return true;
}

void HttpServer::close_connection(int fd) {
    auto it = conns_.find(fd);
    if (it != conns_.end()) {
        epoll_event ev{};
        ev.data.fd = fd;
        ::epoll_ctl(epoll_fd_, EPOLL_CTL_DEL, fd, &ev); // best effort
        conns_.erase(it);
    }
    ::close(fd);
}

void HttpServer::on_readable(int fd) {
    char buf[16384];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n == 0) { // peer closed
            close_connection(fd);
            return;
        }
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            close_connection(fd);
            return;
        }
        auto it = conns_.find(fd);
        if (it == conns_.end()) {
            // New connection: register + create state.
            auto conn = std::make_unique<Connection>();
            conn->fd = fd;
            it = conns_.emplace(fd, std::move(conn)).first;
            epoll_event ev{};
            ev.events = EPOLLIN;
            ev.data.fd = fd;
            ::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, fd, &ev);
        }
        Connection& c = *it->second;

        const ParseStatus st = c.parser.feed(buf, static_cast<size_t>(n));
        if (st == ParseStatus::Bad) {
            HttpResponse res;
            res.status = 400;
            res.body = "bad request";
            c.out_buf = serialize_response(res, false);
            c.close_after_write = true;
            c.want_write = true;
            epoll_event ev{};
            ev.events = EPOLLOUT | EPOLLIN; // drain write even if peer is gone
            ev.data.fd = fd;
            ::epoll_ctl(epoll_fd_, EPOLL_CTL_MOD, fd, &ev);
            return;
        }
        if (st == ParseStatus::Ok) {
            HttpRequest req = c.parser.take_request(); // resets for keep-alive
            // M5.8: stamp caller identity for request logging (llama-swap
            // style "Source/Caller" column). Best-effort; empty on failure.
            if (req.peer.empty()) {
                sockaddr_storage peer_addr{};
                socklen_t peer_len = sizeof(peer_addr);
                if (::getpeername(fd, reinterpret_cast<sockaddr*>(&peer_addr),
                                  &peer_len) == 0) {
                    char host[INET6_ADDRSTRLEN] = {0};
                    char port[8] = {0};
                    if (peer_addr.ss_family == AF_INET) {
                        auto* s4 = reinterpret_cast<sockaddr_in*>(&peer_addr);
                        inet_ntop(AF_INET, &s4->sin_addr, host, sizeof(host));
                        snprintf(port, sizeof(port), "%d",
                                 ntohs(s4->sin_port));
                    } else if (peer_addr.ss_family == AF_INET6) {
                        auto* s6 = reinterpret_cast<sockaddr_in6*>(&peer_addr);
                        inet_ntop(AF_INET6, &s6->sin6_addr, host, sizeof(host));
                        snprintf(port, sizeof(port), "%d",
                                 ntohs(s6->sin6_port));
                    }
                    if (host[0]) req.peer = std::string(host) + ":" + port;
                }
            }
            // Hand off to the worker pool: the event loop NEVER runs
            // handlers, so a long generation cannot block this or any other
            // connection. The fd is paused while a worker owns it; on
            // completion the worker wakes the loop to re-arm EPOLLIN.
            c.busy.store(true, std::memory_order_release);
            c.handed_off.store(true, std::memory_order_release);
            epoll_event ev{};
            ev.events = 0; // paused: worker owns the fd now
            ev.data.fd = fd;
            ::epoll_ctl(epoll_fd_, EPOLL_CTL_MOD, fd, &ev);
            {
                std::lock_guard<std::mutex> lk(job_mtx_);
                jobs_.push_back(Job{&c, std::move(req)});
            }
            job_cv_.notify_one();
            return; // response + keep-alive re-arm happen worker-side
        }
        // NeedMore: read again until EAGAIN.
        if (static_cast<size_t>(n) < sizeof(buf)) break;
    }
}

void HttpServer::on_writable(int fd) {
    auto it = conns_.find(fd);
    if (it == conns_.end()) return;
    Connection& c = *it->second;

    while (!c.out_buf.empty()) {
        const ssize_t n = ::write(fd, c.out_buf.data(), c.out_buf.size());
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) return; // try later
            close_connection(fd);
            return;
        }
        c.out_buf.erase(0, static_cast<size_t>(n));
    }
    // Fully flushed.
    epoll_event ev{};
    ev.events = EPOLLIN;
    ev.data.fd = fd;
    ::epoll_ctl(epoll_fd_, EPOLL_CTL_MOD, fd, &ev);
    c.want_write = false;
    if (c.close_after_write) close_connection(fd);
}

// ---------------------------------------------------------------------------
// Worker pool: handlers run here, never on the event-loop thread.
// ---------------------------------------------------------------------------

void HttpServer::signal_wakeup() {
    if (self_pipe_[1] >= 0) {
        const char b = 2; // 2 = "a connection finished"; 1 = stop
        [[maybe_unused]] ssize_t w = ::write(self_pipe_[1], &b, 1);
    }
}

void HttpServer::run_job(Job& job) {
    Connection& c = *job.conn;
    const HttpRequest& req = job.req;

    const bool client_close =
        req.header("connection") == "close" || req.version == "HTTP/1.0";

    const auto route_it = routes_.find(req.method + " " + req.path);
    HttpResponse res;
    SseStream sse(c.fd);

    int status = 500;
    if (route_it == routes_.end()) {
        res.status = 404;
        res.set("content-type", "text/plain");
        res.body = "not found: " + req.method + " " + req.path;
    } else {
        try {
            status = route_it->second(req, res, sse);
        } catch (const std::exception& e) {
            std::cerr << "[http] handler exception on " << req.path << ": "
                      << e.what() << std::endl;
            status = 500;
        }
    }

    if (!sse.open()) {
        // Buffered path: serialize + write here (worker owns the fd).
        if (res.status == 200 && status != 200) res.status = status;
        const std::string out = serialize_response(res, /*keep_alive=*/!client_close);
        const bool wrote = write_all_blocking(c.fd, out);
        if (opts_.verbose) {
            std::cerr << "[http] " << req.method << " " << req.path
                      << " -> " << res.status << " (" << out.size()
                      << " bytes)" << std::endl;
        }
        if (!wrote) c.close_after.store(true);
    } else if (client_close) {
        c.close_after.store(true);
    }

    // Return the connection to the event loop: clear busy, then wake it so
    // it re-arms EPOLLIN (or closes). Order matters: the loop only re-arms
    // connections whose busy flag is already clear.
    c.busy.store(false, std::memory_order_release);
    signal_wakeup();
}

void HttpServer::worker_main() {
    for (;;) {
        Job job{};
        {
            std::unique_lock<std::mutex> lk(job_mtx_);
            job_cv_.wait(lk, [this] {
                return !jobs_.empty() || workers_stopping_.load();
            });
            if (jobs_.empty()) return; // stopping with nothing left
            job = std::move(jobs_.front());
            jobs_.pop_front();
        }
        run_job(job);
    }
}

void HttpServer::run() {
    running_.store(true, std::memory_order_release);
    std::vector<epoll_event> events(kMaxEvents);
    while (!stop_requested_.load(std::memory_order_relaxed)) {
        const int n = ::epoll_wait(epoll_fd_, events.data(),
                                   static_cast<int>(events.size()), -1);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        for (int i = 0; i < n; ++i) {
            const int fd = events[i].data.fd;
            if (fd == self_pipe_[0]) {
                // Protocol: byte 1 = stop, byte 2 = a worker finished a
                // connection (re-arm it, or close if the worker asked).
                char drain[64];
                bool saw_stop = false, saw_done = false;
                ssize_t got;
                while ((got = ::read(self_pipe_[0], drain, sizeof(drain))) > 0) {
                    for (ssize_t k = 0; k < got; ++k) {
                        if (drain[static_cast<size_t>(k)] == 1) saw_stop = true;
                        else if (drain[static_cast<size_t>(k)] == 2) saw_done = true;
                    }
                }
                if (saw_done) {
                    // Collect first: close_connection() erases from conns_.
                    std::vector<int> to_close;
                    for (auto& [cfd, cu] : conns_) {
                        Connection& c = *cu;
                        if (!c.handed_off.load(std::memory_order_acquire)) continue;
                        if (c.busy.load(std::memory_order_acquire)) continue;
                        c.handed_off.store(false, std::memory_order_release);
                        if (c.close_after.load(std::memory_order_relaxed)) {
                            to_close.push_back(cfd);
                            continue;
                        }
                        epoll_event ev{};
                        ev.events = EPOLLIN; // level-triggered: pending
                        ev.data.fd = cfd;    // keep-alive data fires at once
                        ::epoll_ctl(epoll_fd_, EPOLL_CTL_MOD, cfd, &ev);
                    }
                    for (int cfd : to_close) close_connection(cfd);
                }
                if (saw_stop) {
                    stop_requested_.store(true);
                }
                continue;
            }
            if (fd == listen_fd_) {
                for (;;) {
                    const int cfd = ::accept4(listen_fd_, nullptr, nullptr,
                                              SOCK_NONBLOCK);
                    if (cfd < 0) break;
                    epoll_event ev{};
                    ev.events = EPOLLIN;
                    ev.data.fd = cfd;
                    ::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, cfd, &ev);
                    int one = 1;
                    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                }
                continue;
            }
            // A worker may own this fd (paused via events=0). epoll still
            // reports ERR/HUP regardless of the mask, so guard: the worker's
            // write will fail with EPIPE and set close_after instead.
            {
                auto it = conns_.find(fd);
                if (it != conns_.end() &&
                    it->second->busy.load(std::memory_order_acquire)) {
                    continue;
                }
            }
            if (events[i].events & (EPOLLERR | EPOLLHUP)) {
                close_connection(fd);
                continue;
            }
            if (events[i].events & EPOLLOUT) on_writable(fd);
            if (events[i].events & EPOLLIN) {
                on_readable(fd); // creates connection state on first read
            }
        }
    }
    running_.store(false, std::memory_order_release);
}

bool HttpServer::start() {
    if (listen_fd_ < 0 || epoll_fd_ < 0) return false;
    stop_requested_.store(false);
    workers_stopping_.store(false);
    const int nw = opts_.workers > 0 ? opts_.workers : 1;
    worker_threads_.reserve(static_cast<size_t>(nw));
    for (int i = 0; i < nw; ++i) {
        worker_threads_.emplace_back([this] { worker_main(); });
    }
    thread_ = std::thread([this] { run(); });
    return true;
}

void HttpServer::stop() {
    if (self_pipe_[1] >= 0) {
        const char b = 1;
        [[maybe_unused]] ssize_t w = ::write(self_pipe_[1], &b, 1);
    }
    if (thread_.joinable()) thread_.join();
    // Stop workers after the loop (no new jobs can arrive once it exits).
    // In-flight handlers run to completion — same shutdown semantics as the
    // old inline-dispatch server (stop() blocked on the running handler).
    workers_stopping_.store(true);
    job_cv_.notify_all();
    for (auto& t : worker_threads_) {
        if (t.joinable()) t.join();
    }
    worker_threads_.clear();
    std::lock_guard<std::mutex> lk(job_mtx_);
    jobs_.clear();
}

} // namespace neuralix::server