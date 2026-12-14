// SPDX-License-Identifier: Apache-2.0
// engine_channel.cpp: RequestStream and the name tables of the engine channel types.

#include "server/runners/engine_channel.h"

#include <chrono>
#include <mutex>
#include <optional>
#include <string_view>
#include <utility>

namespace ulie::server {

std::string_view finish_reason_name(FinishReason reason) noexcept {
    switch (reason) {
        case FinishReason::kNone:
            return "";
        case FinishReason::kStop:
            return "stop";
        case FinishReason::kLength:
            return "length";
        case FinishReason::kAbort:
            return "abort";
        case FinishReason::kError:
            return "error";
    }
    return "";
}

std::string_view engine_state_name(EngineState state) noexcept {
    switch (state) {
        case EngineState::kLoading:
            return "loading";
        case EngineState::kReady:
            return "ready";
        case EngineState::kDraining:
            return "draining";
        case EngineState::kStopped:
            return "stopped";
    }
    return "unknown";
}

void RequestStream::push(EngineEvent event) {
    {
        const std::scoped_lock lock(mutex_);
        events_.push_back(std::move(event));
    }
    cv_.notify_one();
}

std::optional<EngineEvent> RequestStream::next(std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    if (!cv_.wait_for(lock, timeout, [this] { return !events_.empty(); })) {
        return std::nullopt;
    }
    EngineEvent event = std::move(events_.front());
    events_.pop_front();
    return event;
}

}  // namespace ulie::server
