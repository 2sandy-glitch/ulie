// SPDX-License-Identifier: Apache-2.0
// stop_checker.cpp: EOS and stop ids, max_tokens, and stop strings with hold-back.

#include "sampler/stop_checker.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "sampler/sampling_params.h"
#include "ulie/check.h"

namespace ulie::sampler {

namespace {

// True for a UTF-8 continuation byte (10xxxxxx).
bool is_continuation(char c) noexcept {
    return (static_cast<unsigned char>(c) & 0xC0U) == 0x80U;
}

}  // namespace

std::string_view finish_reason_name(FinishReason reason) noexcept {
    switch (reason) {
        case FinishReason::kStop:
            return "stop";
        case FinishReason::kLength:
            return "length";
        case FinishReason::kNone:
            break;
    }
    return "";
}

StopChecker::StopChecker(const SamplingParams& params, std::span<const int32_t> eos_ids)
    : stop_ids_(params.stop_token_ids.begin(), params.stop_token_ids.end()),
      stop_strings_(params.stop),
      max_tokens_(static_cast<std::size_t>(std::max<int64_t>(params.max_tokens, 1))) {
    if (!params.ignore_eos) {
        stop_ids_.insert(stop_ids_.end(), eos_ids.begin(), eos_ids.end());
    }
    for (const std::string& s : stop_strings_) {
        hold_back_ = std::max(hold_back_, s.empty() ? 0 : s.size() - 1);
    }
}

bool StopChecker::accept_token(int32_t id) {
    ULIE_CHECK(!finished(), "StopChecker::accept_token after the sequence finished");
    ++tokens_;
    if (std::ranges::find(stop_ids_, id) != stop_ids_.end()) {
        reason_ = FinishReason::kStop;
        return false;
    }
    if (tokens_ >= max_tokens_) {
        reason_ = FinishReason::kLength;
    }
    return true;
}

std::string StopChecker::add_text(std::string_view piece) {
    if (text_stopped_) {
        return {};
    }
    pending_.append(piece);
    // Earliest-ending match; on a tie the earliest start. Text before pending_ was checked by
    // earlier calls and had no match, and pending_ keeps its last hold_back_ bytes, so every
    // match that can end in the new piece lies inside pending_.
    std::size_t best_start = std::string::npos;
    std::size_t best_end = std::string::npos;
    for (const std::string& s : stop_strings_) {
        const std::size_t at = pending_.find(s);
        if (at == std::string::npos) {
            continue;
        }
        const std::size_t end = at + s.size();
        if (best_end == std::string::npos || end < best_end ||
            (end == best_end && at < best_start)) {
            best_start = at;
            best_end = end;
            matched_stop_ = s;
        }
    }
    if (best_start != std::string::npos) {
        std::string out = pending_.substr(0, best_start);
        pending_.clear();
        text_stopped_ = true;
        reason_ = FinishReason::kStop;
        return out;
    }
    std::size_t cut = pending_.size() > hold_back_ ? pending_.size() - hold_back_ : 0;
    while (cut > 0 && cut < pending_.size() && is_continuation(pending_[cut])) {
        --cut;
    }
    std::string out = pending_.substr(0, cut);
    pending_.erase(0, cut);
    return out;
}

std::string StopChecker::finish() {
    std::string out;
    out.swap(pending_);
    return out;
}

}  // namespace ulie::sampler
