// SPDX-License-Identifier: Apache-2.0
// httplib_server.cpp: HttpServer over cpp-httplib (the only file that includes httplib.h).

#include <algorithm>
#include <cstddef>
#include <ctime>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include <httplib.h>

#include "server/http/http_server.h"
#include "ulie/status.h"

namespace ulie::server {

namespace {

bool iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto lower = [](char c) {
            return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c;
        };
        if (lower(a[i]) != lower(b[i])) {
            return false;
        }
    }
    return true;
}

class HttplibSink final : public StreamSink {
public:
    explicit HttplibSink(httplib::DataSink& sink) : sink_(sink) {}

    bool write(std::string_view data) override {
        if (failed_) {
            return false;
        }
        failed_ = !sink_.write(data.data(), data.size());
        return !failed_;
    }

    bool is_writable() override { return !failed_ && sink_.is_writable(); }

    [[nodiscard]] bool failed() const noexcept { return failed_; }

private:
    httplib::DataSink& sink_;
    bool failed_ = false;
};

class HttplibServer final : public HttpServer {
public:
    explicit HttplibServer(const HttpServerOptions& options) {
        server_.set_payload_max_length(options.max_body_bytes);
        server_.set_read_timeout(static_cast<time_t>(options.read_timeout.count()), 0);
        server_.set_write_timeout(static_cast<time_t>(options.write_timeout.count()), 0);
        server_.set_keep_alive_timeout(static_cast<time_t>(options.keep_alive_timeout.count()));
        if (options.threads > 0) {
            const std::size_t threads = options.threads;
            server_.new_task_queue = [threads] {
                // httplib takes ownership of the queue it gets from this factory.
                return new httplib::ThreadPool(threads);  // NOLINT(cppcoreguidelines-owning-memory)
            };
        }
        const auto route = [this](const httplib::Request& req, httplib::Response& res) {
            dispatch(req, res);
        };
        // Every path and method reaches the one ULIE handler; ULIE does the routing.
        server_.Get(".*", route);
        server_.Post(".*", route);
        server_.Put(".*", route);
        server_.Delete(".*", route);
        server_.Patch(".*", route);
        server_.Options(".*", route);
        server_.set_error_handler([this](const httplib::Request&, httplib::Response& res) {
            if (!res.body.empty() || !error_body_) {
                return httplib::Server::HandlerResponse::Unhandled;
            }
            res.set_content(error_body_(res.status), "application/json");
            return httplib::Server::HandlerResponse::Handled;
        });
    }

    void set_handler(HttpHandler handler) override { handler_ = std::move(handler); }

    void set_error_body(HttpErrorBody error_body) override { error_body_ = std::move(error_body); }

    Result<int> bind(const std::string& host, int port) override {
        if (port == 0) {
            const int bound = server_.bind_to_any_port(host);
            if (bound <= 0) {
                return Status::io_error("cannot bind " + host + " to a free port");
            }
            return bound;
        }
        if (!server_.bind_to_port(host, port)) {
            return Status::io_error("cannot bind " + host + ":" + std::to_string(port) +
                                    " (in use, or not an address of this machine)");
        }
        return port;
    }

    Status serve() override {
        if (!server_.listen_after_bind()) {
            return Status::io_error("the HTTP server stopped with an error");
        }
        return {};
    }

    void stop() override { server_.stop(); }

private:
    void dispatch(const httplib::Request& req, httplib::Response& res) const {
        HttpRequest in;
        in.method = req.method;
        in.path = req.path;
        in.body = req.body;
        in.headers.reserve(req.headers.size());
        for (const auto& [name, value] : req.headers) {
            in.headers.emplace_back(name, value);
        }
        in.is_connection_closed = req.is_connection_closed;
        HttpResponse out = handler_(in);
        res.status = out.status;
        for (auto& [name, value] : out.headers) {
            res.set_header(name, value);
        }
        if (!out.stream) {
            res.set_content(std::move(out.body), out.content_type);
            return;
        }
        auto stream = std::make_shared<std::function<void(StreamSink&)>>(std::move(out.stream));
        res.set_chunked_content_provider(out.content_type,
                                         [stream](std::size_t /*offset*/, httplib::DataSink& sink) {
                                             HttplibSink ours(sink);
                                             (*stream)(ours);
                                             if (ours.failed()) {
                                                 return false;
                                             }
                                             sink.done();
                                             return true;
                                         });
    }

    httplib::Server server_;
    HttpHandler handler_;
    HttpErrorBody error_body_;
};

}  // namespace

std::string_view HttpRequest::header(std::string_view name) const noexcept {
    for (const auto& [key, value] : headers) {
        if (iequals(key, name)) {
            return value;
        }
    }
    return {};
}

std::size_t http_threads(std::size_t max_running, std::size_t max_waiting) noexcept {
    constexpr std::size_t kSpare = 16;
    constexpr std::size_t kMax = 1024;
    return std::min(kMax, std::min(kMax, max_running) + std::min(kMax, max_waiting) + kSpare);
}

std::unique_ptr<HttpServer> HttpServer::create(const HttpServerOptions& options) {
    return std::make_unique<HttplibServer>(options);
}

}  // namespace ulie::server
