#include "server/http_server.hpp"

#include <cerrno>
#include <csignal>
#include <fcntl.h>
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
} // namespace

// ---------------------------------------------------------------------------
// SseStream
// ---------------------------------------------------------------------------

bool SseStream::write_all(const std::string& data) {
    if (data.empty()) return true;
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::write(fd_, data.data() + off, data.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN) { // blocking fd in practice; treat as gone
                return false;
            }
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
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
    std::string out_buf;          // pending response bytes
    bool want_write = false;      // EPOLLOUT registered
    bool close_after_write = false;
    bool streaming = false;       // handler used SseStream (response already sent)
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
            const bool client_close =
                req.header("connection") == "close" ||
                req.version == "HTTP/1.0";
            dispatch(c, req);
            if (c.streaming) {
                // Handler already wrote the full response to fd.
                if (client_close) { close_connection(fd); return; }
                continue; // keep-alive: loop for next request
            }
            // Buffered response serialized inside dispatch().
            c.want_write = true;
            c.close_after_write = client_close;
            epoll_event ev{};
            ev.events = EPOLLIN;
            if (!c.out_buf.empty()) ev.events |= EPOLLOUT;
            ev.data.fd = fd;
            ::epoll_ctl(epoll_fd_, EPOLL_CTL_MOD, fd, &ev);
            if (c.close_after_write && c.out_buf.empty()) {
                close_connection(fd);
                return;
            }
            return; // wait for writability / next read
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

void HttpServer::dispatch(Connection& c, const HttpRequest& req) {
    const auto route_it = routes_.find(req.method + " " + req.path);

    HttpResponse res;
    SseStream sse(c.fd);
    c.streaming = false;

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

    if (sse.open()) {
        // Handler streamed the response directly (SSE); res is ignored.
        c.streaming = true;
        return;
    }
    // Buffered path: handler may have set res.status via its return value.
    if (res.status == 200 && status != 200) res.status = status;
    c.out_buf = serialize_response(res, /*keep_alive=*/true);
    if (opts_.verbose) {
        std::cerr << "[http] " << req.method << " " << req.path
                  << " -> " << res.status << " (" << c.out_buf.size()
                  << " bytes)" << std::endl;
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
                char drain[64];
                while (::read(self_pipe_[0], drain, sizeof(drain)) > 0) {}
                stop_requested_.store(true);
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
    thread_ = std::thread([this] { run(); });
    return true;
}

void HttpServer::stop() {
    if (self_pipe_[1] >= 0) {
        const char b = 1;
        [[maybe_unused]] ssize_t w = ::write(self_pipe_[1], &b, 1);
    }
    if (thread_.joinable()) thread_.join();
}

} // namespace neuralix::server