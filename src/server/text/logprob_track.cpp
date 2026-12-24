// SPDX-License-Identifier: Apache-2.0
// logprob_track.cpp: log-probability entries in step with the released text.

#include "server/text/logprob_track.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string_view>
#include <utility>
#include <vector>

namespace ulie::server {

std::int64_t count_characters(std::string_view utf8) noexcept {
    return std::ranges::count_if(
        utf8, [](char c) { return (static_cast<unsigned char>(c) & 0xC0U) != 0x80U; });
}

void LogprobTrack::add(LogprobEntry entry, std::string_view piece) {
    entry.text_offset = decoded_;
    waiting_.push_back(std::move(entry));
    add_text(piece);
}

void LogprobTrack::add_text(std::string_view piece) {
    decoded_ += count_characters(piece);
}

std::vector<LogprobEntry> LogprobTrack::release(std::string_view text) {
    sent_ += count_characters(text);
    // Offsets never decrease, so the ready entries are the first ones.
    const auto end = std::ranges::find_if(
        waiting_, [this](const LogprobEntry& e) { return e.text_offset >= sent_; });
    std::vector<LogprobEntry> out(std::make_move_iterator(waiting_.begin()),
                                  std::make_move_iterator(end));
    waiting_.erase(waiting_.begin(), end);
    return out;
}

std::vector<LogprobEntry> LogprobTrack::release_all() {
    return std::exchange(waiting_, {});
}

}  // namespace ulie::server
