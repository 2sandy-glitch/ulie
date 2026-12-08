// SPDX-License-Identifier: Apache-2.0
// sampler/stop_checker.h: when a sequence ends, and which text may be sent so far (FR-D06, D07).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sampler/sampling_params.h"

namespace ulie::sampler {

enum class FinishReason : uint8_t {
    kNone,    // still running
    kStop,    // an EOS id, a stop token id or a stop string
    kLength,  // max_tokens reached
};

// "stop", "length", or "" for kNone (the OpenAI finish_reason values).
[[nodiscard]] std::string_view finish_reason_name(FinishReason reason) noexcept;

// Stop rules of one sequence. Per generated token the caller does:
//   if (checker.accept_token(id)) { send(checker.add_text(decoder.push(id))); }
//   if (checker.finished()) { stop; }
// and at the end: send(checker.add_text(decoder.finish())); send(checker.finish());
// Token-id rules run first, before any detokenizing (FR-D06):
//   - an EOS id (unless ignore_eos) or a stop token id ends the sequence with kStop, and its text
//     is not part of the output;
//   - the max_tokens-th token ends it with kLength; its text is still added.
// Stop strings are matched on the decoded text (FR-D07). The match that ends first wins (on a tie,
// the one that starts first), so the result does not depend on how the text was split into
// tokens. The output is the text before the match; the stop string itself is not sent (OpenAI).
// While no stop string has matched, add_text() holds back the last (longest stop string - 1)
// bytes, moved back to a UTF-8 character boundary, so a stop string split over tokens is never
// partly sent. Text pieces must be whole UTF-8 characters (StreamingDecoder output).
class StopChecker {
public:
    // eos_ids: the model's end ids (generation_config.json); ignored when params.ignore_eos.
    StopChecker(const SamplingParams& params, std::span<const int32_t> eos_ids);

    // Counts the token and applies the token-id rules. True when its text should be decoded and
    // passed to add_text(); false when it ended the sequence as a stop id. Must not be called
    // after finished().
    [[nodiscard]] bool accept_token(int32_t id);

    // Adds decoded text (of accepted tokens, or a decoder's held-back tail at the end); returns the
    // text that is safe to send now. After a stop string matches it returns the text before the
    // match, finished() is true with kStop, and later calls return nothing.
    [[nodiscard]] std::string add_text(std::string_view piece);

    // The held-back text, to send when the sequence ends without a stop string (or is ended by
    // the caller). Empty after a stop string matched.
    [[nodiscard]] std::string finish();

    [[nodiscard]] bool finished() const noexcept { return reason_ != FinishReason::kNone; }

    [[nodiscard]] FinishReason reason() const noexcept { return reason_; }

    // Tokens accepted so far, stop ids included.
    [[nodiscard]] std::size_t tokens() const noexcept { return tokens_; }

    // The stop string that matched, or empty.
    [[nodiscard]] const std::string& matched_stop() const noexcept { return matched_stop_; }

private:
    std::vector<int32_t> stop_ids_;  // EOS (unless ignore_eos) plus stop_token_ids
    std::vector<std::string> stop_strings_;
    std::size_t hold_back_ = 0;  // longest stop string - 1, in bytes
    std::size_t max_tokens_ = 0;
    std::size_t tokens_ = 0;
    bool text_stopped_ = false;  // a stop string matched: no more text
    FinishReason reason_ = FinishReason::kNone;
    std::string pending_;  // decoded text not sent yet
    std::string matched_stop_;
};

}  // namespace ulie::sampler
