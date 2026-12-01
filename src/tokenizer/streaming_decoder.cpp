// SPDX-License-Identifier: Apache-2.0
// streaming_decoder.cpp: ids to text pieces without splitting a UTF-8 character.
//
// Method (Hugging Face tokenizers' DecodeStream, also used by vLLM and TGI): keep the ids of the
// last released piece as context, decode context + held ids, and release the text past the
// context's own decode once it does not end in U+FFFD. Decoding whole windows instead of single
// ids keeps decoders that depend on neighbours (metaspace's leading space, byte fallback) right.

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>

#include "ulie/tokenizer.h"

namespace ulie::tokenizer {

namespace {

// U+FFFD REPLACEMENT CHARACTER in UTF-8: decode writes it for bytes that are not yet a character.
constexpr std::string_view kReplacement = "\xEF\xBF\xBD";

bool ends_with_replacement(std::string_view text) {
    return text.ends_with(kReplacement);
}

}  // namespace

Result<std::string> StreamingDecoder::emit(const std::string& text) {
    if (!text.starts_with(prefix_text_)) {
        // Cannot happen for prefix-stable decoders; report it rather than emit wrong text.
        return Status::internal(
            "streaming decode: the decoded text no longer starts with the "
            "text already released");
    }
    std::string piece = text.substr(prefix_text_.size());
    // The held ids become the new context.
    const auto held = static_cast<std::ptrdiff_t>(prefix_count_);
    ids_.erase(ids_.begin(), ids_.begin() + held);
    prefix_count_ = ids_.size();
    ULIE_ASSIGN_OR_RETURN(prefix_text_, tokenizer_->decode(ids_, skip_special_));
    return piece;
}

Result<std::string> StreamingDecoder::push(TokenId id) {
    if (id < 0 || id >= tokenizer_->vocab_size()) {
        return Status::invalid_argument("token id " + std::to_string(id) +
                                        " is out of range (vocabulary size " +
                                        std::to_string(tokenizer_->vocab_size()) + ")");
    }
    ids_.push_back(id);
    auto decoded = tokenizer_->decode(ids_, skip_special_);
    if (!decoded.ok()) {
        ids_.pop_back();
        return std::move(decoded).status();
    }
    const std::string text = std::move(decoded).value();
    const std::size_t held = ids_.size() - prefix_count_;
    const bool grew = text.size() > prefix_text_.size();
    // At the cap, release even a trailing U+FFFD (or nothing, for ids that decode to no text,
    // such as skipped special tokens) so the window stays bounded.
    const bool at_cap = held >= kMaxHeldIds && text.size() >= prefix_text_.size();
    if ((grew && !ends_with_replacement(text)) || at_cap) {
        return emit(text);
    }
    return std::string();
}

Result<std::string> StreamingDecoder::finish() {
    std::string piece;
    if (ids_.size() > prefix_count_) {
        ULIE_ASSIGN_OR_RETURN(const std::string text, tokenizer_->decode(ids_, skip_special_));
        if (text.size() > prefix_text_.size()) {
            ULIE_ASSIGN_OR_RETURN(piece, emit(text));
        }
    }
    ids_.clear();
    prefix_count_ = 0;
    prefix_text_.clear();
    return piece;
}

}  // namespace ulie::tokenizer
