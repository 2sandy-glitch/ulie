// SPDX-License-Identifier: Apache-2.0
// server/text/stop_matcher.h: stop strings matched across token boundaries. Text that could still
// be the start of a stop string is held back; the stop string itself is never sent.
#pragma once

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ulie::server {

class StopMatcher {
public:
    explicit StopMatcher(std::vector<std::string> stops) : stops_(std::move(stops)) {}

    struct Output {
        std::string text;      // safe to send now
        bool stopped = false;  // a stop string matched; nothing after it is sent
    };

    // Adds a decoded piece (whole UTF-8 characters).
    [[nodiscard]] Output push(std::string_view piece);

    // The held-back text at the end of generation.
    [[nodiscard]] std::string flush();

private:
    std::vector<std::string> stops_;
    std::string held_;
    bool stopped_ = false;
};

}  // namespace ulie::server
