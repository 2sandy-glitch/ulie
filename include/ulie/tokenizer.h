// SPDX-License-Identifier: Apache-2.0
// ulie/tokenizer.h: text to token ids and back, through the Rust shim over Hugging Face
// tokenizers (ADR-0006), plus a streaming decoder that never splits a UTF-8 character.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ulie/status.h"

// The shim's handle type (src/tokenizer/shim/ulie_tok.h); opaque here.
struct UlieTok;

namespace ulie::tokenizer {

using TokenId = std::int32_t;

class StreamingDecoder;

// A loaded tokenizer.json. Immutable after open(), so one instance may be shared by threads.
// Every method returns errors as values; no exception leaves this class (std::bad_alloc aside).
class Tokenizer {
public:
    // Loads `tokenizer.json`. NotFound / IoError when the file cannot be read, ParseError when it
    // is not a valid Hugging Face tokenizer file.
    static Result<Tokenizer> open(const std::filesystem::path& tokenizer_json);
    // Parses tokenizer.json content held in memory.
    static Result<Tokenizer> from_json(std::string_view json);

    Tokenizer(Tokenizer&&) noexcept = default;
    Tokenizer& operator=(Tokenizer&&) noexcept = default;
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    ~Tokenizer() = default;

    // Ids for UTF-8 `text`. add_special adds the post-processor tokens, as Hugging Face's
    // add_special_tokens=True does (Llama 3 prepends BOS; Qwen adds nothing).
    [[nodiscard]] Result<std::vector<TokenId>> encode(std::string_view text,
                                                      bool add_special) const;
    // A lower bound for encode(text).size(), much cheaper than encoding: a text whose bound is over
    // a limit cannot fit in it. 0 = nothing known (also for text that encode() refuses). No bound
    // for tokenizers that may drop text or put any length of it into one token.
    [[nodiscard]] std::size_t min_tokens(std::string_view text) const noexcept;
    // Text for `ids`. Every id must be in [0, vocab_size()). An incomplete UTF-8 sequence becomes
    // U+FFFD, exactly as Hugging Face decode does.
    [[nodiscard]] Result<std::string> decode(std::span<const TokenId> ids, bool skip_special) const;

    // The bytes one id stands for, as they appear inside a text: " Paris" keeps its space, and a
    // token that is only part of a character gives those bytes (decode() would give U+FFFD). A
    // special token gives its name. kInvalidArgument for an id outside [0, vocab_size()).
    [[nodiscard]] Result<std::string> token_bytes(TokenId id) const;

    [[nodiscard]] std::optional<TokenId> token_to_id(std::string_view token) const;
    [[nodiscard]] std::optional<std::string> id_to_token(TokenId id) const;

    // Number of ids, added tokens included.
    [[nodiscard]] std::int32_t vocab_size() const noexcept { return vocab_size_; }

    // Ids of the added tokens marked special (<|im_end|>, <|eot_id|>, ...), ascending.
    [[nodiscard]] std::span<const TokenId> special_ids() const noexcept { return special_ids_; }

    [[nodiscard]] bool is_special(TokenId id) const noexcept;

private:
    struct Deleter {
        void operator()(UlieTok* tok) const noexcept;
    };

    explicit Tokenizer(UlieTok* handle);
    static Result<Tokenizer> adopt(UlieTok* handle);

    std::unique_ptr<UlieTok, Deleter> handle_;
    std::int32_t vocab_size_ = 0;
    std::vector<TokenId> special_ids_;
};

// Turns a stream of generated ids into text pieces. A piece is released only when it ends on a
// whole UTF-8 character: bytes of a character split across tokens (Tamil, emoji, CJK) are held
// back until the character is complete. Joining every push() result and finish() gives exactly
// Tokenizer::decode() of all ids. Works for any decoder (byte-level, metaspace, byte fallback)
// because it diffs whole-window decodes, the method of Hugging Face's DecodeStream.
//
// The tokenizer must outlive the decoder. One decoder per sequence; not thread-safe.
class StreamingDecoder {
public:
    StreamingDecoder(const Tokenizer& tokenizer, bool skip_special) noexcept
        : tokenizer_(&tokenizer), skip_special_(skip_special) {}

    // Adds one id; returns the new text, possibly empty while bytes are held back.
    // An id at or past vocab_size() adds no text: models pad their output layer, so the sampler may
    // pick an id the tokenizer does not have. kInvalidArgument for a negative id.
    [[nodiscard]] Result<std::string> push(TokenId id);
    // Ends the stream: returns the held-back text (an incomplete character becomes U+FFFD, as in
    // decode()) and resets the decoder.
    [[nodiscard]] Result<std::string> finish();

    // After this many held ids a piece is released even if it ends in U+FFFD, so a model that
    // emits broken bytes cannot make the window grow without bound. A UTF-8 character has at
    // most 4 bytes, so a real character never needs more than 4 byte tokens.
    static constexpr std::size_t kMaxHeldIds = 16;

private:
    Result<std::string> emit(const std::string& text);

    const Tokenizer* tokenizer_;
    bool skip_special_;
    std::vector<TokenId> ids_;      // context ids (last released piece) followed by held ids
    std::size_t prefix_count_ = 0;  // how many of ids_ are context
    std::string prefix_text_;       // decode of ids_[0, prefix_count_)
};

}  // namespace ulie::tokenizer
