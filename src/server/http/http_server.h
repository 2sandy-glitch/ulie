// SPDX-License-Identifier: Apache-2.0
// server/http/http_server.h: ULIE's own small HTTP server interface (ADR-0011), so the library
// behind it (cpp-httplib today) can be swapped. One handler sees every request; routing is ULIE's.
#pragma once

#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ulie/status.h"

namespace ulie::server {

using HttpHeaders = std::vector<std::pair<std::string, std::string>>;

struct HttpRequest {
    std::string method;  // "GET", "POST", ...
    std::string path;    // without the query string
    HttpHeaders headers;
    std::string body;
    // When the request object was made, which the HTTP layer does on receipt (TTFT and end-to-end
    // latency start here, T18).
    std::chrono::steady_clock::time_point received = std::chrono::steady_clock::now();
    // True once the client has gone away (non-streamed requests poll it while they wait).
    std::function<bool()> is_connection_closed = [] {
        return false;
    };

    // The first header with this name, compared ignoring ASCII case; "" when absent.
    [[nodiscard]] std::string_view header(std::string_view name) const noexcept;
};

// Where a streamed body goes. write() returns false once the client is gone.
class StreamSink {
public:
    StreamSink() = default;
    StreamSink(const StreamSink&) = delete;
    StreamSink& operator=(const StreamSink&) = delete;
    StreamSink(StreamSink&&) = delete;
    StreamSink& operator=(StreamSink&&) = delete;
    virtual ~StreamSink() = default;

    [[nodiscard]] virtual bool write(std::string_view data) = 0;
    // False when the client has closed the connection (checked without writing).
    [[nodiscard]] virtual bool is_writable() = 0;
};

struct HttpResponse {
    int status = 200;
    std::string content_type = "application/json";
    HttpHeaders headers;
    std::string body;
    // When set, the body is streamed (chunked): called on the connection's thread after the status
    // and headers are sent, and runs until the response is complete. It is never called when the
    // client is gone by then or the server stops, so clean-up belongs in the destructor of
    // something the function owns.
    std::function<void(StreamSink&)> stream;
};

using HttpHandler = std::function<HttpResponse(const HttpRequest&)>;

// Maps a status the HTTP library produces by itself (404 before routing is impossible here,
// but 400 bad framing, 413 body too large, ...) to a JSON body.
using HttpErrorBody = std::function<std::string(int status)>;

struct HttpServerOptions {
    std::size_t max_body_bytes = std::size_t{8} << 20U;
    std::chrono::seconds read_timeout{30};  // header and body reads
    std::chrono::seconds write_timeout{30};
    std::chrono::seconds keep_alive_timeout{5};
    std::size_t threads = 0;  // 0: the library default
};

// Threads for a server that runs max_running answers at once and queues max_waiting more: a
// connection keeps its thread until its answer is complete, so each of them needs one, plus a few
// for refusals, /health and /metrics. With fewer, extra clients would wait unseen for a thread
// instead of getting a 503. At most 1024.
[[nodiscard]] std::size_t http_threads(std::size_t max_running, std::size_t max_waiting) noexcept;

class HttpServer {
public:
    // The cpp-httplib implementation.
    static std::unique_ptr<HttpServer> create(const HttpServerOptions& options);

    HttpServer() = default;
    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;
    HttpServer(HttpServer&&) = delete;
    HttpServer& operator=(HttpServer&&) = delete;
    virtual ~HttpServer() = default;

    // Call both before bind().
    virtual void set_handler(HttpHandler handler) = 0;
    virtual void set_error_body(HttpErrorBody error_body) = 0;

    // Binds `host:port`; port 0 picks a free port. Returns the bound port.
    [[nodiscard]] virtual Result<int> bind(const std::string& host, int port) = 0;

    // Serves until stop(); returns after in-flight requests finish and their responses are gone.
    [[nodiscard]] virtual Status serve() = 0;

    // Stops accepting and wakes serve(). Safe from any thread, more than once.
    virtual void stop() = 0;
};

}  // namespace ulie::server
