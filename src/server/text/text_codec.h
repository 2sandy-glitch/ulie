// SPDX-License-Identifier: Apache-2.0
// server/text/text_codec.h: what the API layer needs from a tokenizer: encode a prompt, render and
// encode a chat, and decode generated ids into whole-character text pieces.
// Implementations: HfTextCodec (the model's tokenizer and chat template) and ByteCodec (one id
// per byte, for the fake engine).
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "server/runners/engine_channel.h"
#include "ulie/status.h"

namespace ulie::server {

// One chat message after parsing: role is system, user or assistant; content is plain text.
struct ChatTurn {
    std::string role;
    std::string content;
};

struct ChatEncodeOptions {
    std::optional<bool> enable_thinking;  // chat_template_kwargs.enable_thinking
};

// Streaming detokenizer for one request: push ids, get text that ends on a whole character.
class TokenDecoder {
public:
    TokenDecoder() = default;
    TokenDecoder(const TokenDecoder&) = delete;
    TokenDecoder& operator=(const TokenDecoder&) = delete;
    TokenDecoder(TokenDecoder&&) = delete;
    TokenDecoder& operator=(TokenDecoder&&) = delete;
    virtual ~TokenDecoder() = default;

    [[nodiscard]] virtual Result<std::string> push(TokenId id) = 0;
    // The held-back rest (an incomplete character becomes U+FFFD).
    [[nodiscard]] virtual Result<std::string> finish() = 0;
};

// Immutable after construction; shared by all HTTP threads.
class TextCodec {
public:
    TextCodec() = default;
    TextCodec(const TextCodec&) = delete;
    TextCodec& operator=(const TextCodec&) = delete;
    TextCodec(TextCodec&&) = delete;
    TextCodec& operator=(TextCodec&&) = delete;
    virtual ~TextCodec() = default;

    // A completion prompt, with the tokenizer's special tokens (BOS for Llama 3).
    [[nodiscard]] virtual Result<std::vector<TokenId>> encode_prompt(
        std::string_view text) const = 0;

    // A chat rendered by the chat template with the generation prompt, then encoded without
    // special tokens (as transformers does). kNotFound: the model has no chat template;
    // kInvalidArgument: the template rejected the messages; kResourceExhausted: template limits.
    [[nodiscard]] virtual Result<std::vector<TokenId>> encode_chat(
        const std::vector<ChatTurn>& messages, const ChatEncodeOptions& options) const = 0;

    [[nodiscard]] virtual std::unique_ptr<TokenDecoder> make_decoder() const = 0;

    // The bytes one token stands for (log-probabilities show them); not always valid UTF-8 alone.
    // kInvalidArgument for an id outside the vocabulary.
    [[nodiscard]] virtual Result<std::string> token_bytes(TokenId id) const = 0;

    [[nodiscard]] virtual std::int32_t vocab_size() const noexcept = 0;
};

}  // namespace ulie::server
