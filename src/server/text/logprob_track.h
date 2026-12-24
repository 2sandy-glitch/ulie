// SPDX-License-Identifier: Apache-2.0
// server/text/logprob_track.h: pairs the log-probability entries of generated tokens with the text
// that is really sent (ST4). Text can be held back (a character split over tokens, a possible stop
// string) or never sent (the stop string itself), so an entry waits until text that starts at or
// before its token's first character is released.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ulie::server {

// A token as the API shows it. `bytes` is empty for an id the tokenizer does not know (a model's
// vocabulary can be padded past the tokenizer's).
struct LogprobToken {
    std::int32_t id = 0;
    std::optional<std::string> bytes;
    double logprob = 0.0;
};

struct LogprobEntry {
    LogprobToken token;
    std::vector<LogprobToken> top;  // best first
    std::int64_t text_offset = 0;   // characters of the output before this token; set by add()
};

class LogprobTrack {
public:
    // A generated token whose push into the decoder gave `piece` (often empty).
    void add(LogprobEntry entry, std::string_view piece);

    // Text the decoder gave without a token (its held tail at the end).
    void add_text(std::string_view piece);

    // The entries to send together with `text`, the next text the client gets.
    [[nodiscard]] std::vector<LogprobEntry> release(std::string_view text);

    // The entries left at the end of a sequence that was not stopped (max_tokens).
    [[nodiscard]] std::vector<LogprobEntry> release_all();

private:
    std::vector<LogprobEntry> waiting_;
    std::int64_t decoded_ = 0;  // characters decoded so far
    std::int64_t sent_ = 0;     // characters released so far
};

// Unicode characters in well-formed UTF-8 text.
[[nodiscard]] std::int64_t count_characters(std::string_view utf8) noexcept;

}  // namespace ulie::server
