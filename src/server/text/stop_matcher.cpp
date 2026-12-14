// SPDX-License-Identifier: Apache-2.0
// stop_matcher.cpp: earliest stop-string match plus prefix hold-back.

#include "server/text/stop_matcher.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>

namespace ulie::server {

StopMatcher::Output StopMatcher::push(std::string_view piece) {
    Output out;
    if (stopped_) {
        out.stopped = true;
        return out;
    }
    held_ += piece;
    if (stops_.empty()) {
        out.text.swap(held_);
        return out;
    }
    // The earliest match wins.
    std::size_t first = std::string::npos;
    for (const std::string& stop : stops_) {
        first = std::min(first, held_.find(stop));
    }
    if (first != std::string::npos) {
        stopped_ = true;
        out.stopped = true;
        out.text = held_.substr(0, first);
        held_.clear();
        return out;
    }
    // Hold back the longest tail that is a proper prefix of some stop string.
    std::size_t keep = 0;
    for (const std::string& stop : stops_) {
        const std::size_t max_len = std::min(stop.size() - 1, held_.size());
        for (std::size_t len = max_len; len > keep; --len) {
            if (std::string_view(held_).substr(held_.size() - len) ==
                std::string_view(stop).substr(0, len)) {
                keep = len;
                break;
            }
        }
    }
    out.text = held_.substr(0, held_.size() - keep);
    held_.erase(0, held_.size() - keep);
    return out;
}

std::string StopMatcher::flush() {
    std::string out;
    if (!stopped_) {
        out.swap(held_);
    }
    held_.clear();
    return out;
}

}  // namespace ulie::server
