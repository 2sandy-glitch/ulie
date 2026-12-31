// SPDX-License-Identifier: Apache-2.0
// server/text/byte_codec.h: a TextCodec with one id per byte (vocabulary 256), for the fake engine.
// The chat "template" is "<|role|>\ncontent\n" per message, then "<|assistant|>\n".
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "server/text/text_codec.h"
#include "ulie/status.h"

namespace ulie::server {

class ByteCodec final : public TextCodec {
public:
    [[nodiscard]] Result<std::string> render_chat(const std::vector<ChatTurn>& messages,
                                                  const ChatEncodeOptions& options) const override;
    [[nodiscard]] Result<std::vector<TokenId>> encode(std::string_view text,
                                                      bool add_special) const override;

    [[nodiscard]] std::size_t min_tokens(std::string_view text) const noexcept override {
        return text.size();
    }

    [[nodiscard]] std::unique_ptr<TokenDecoder> make_decoder() const override;

    [[nodiscard]] Result<std::string> token_bytes(TokenId id) const override;

    [[nodiscard]] std::int32_t vocab_size() const noexcept override { return 256; }
};

// The length of the longest prefix of `bytes` that ends on a whole UTF-8 character. A broken
// lead or continuation byte counts as one character, so the result only holds back a real,
// still incomplete sequence at the end (at most 3 bytes).
std::size_t complete_utf8_prefix(std::string_view bytes) noexcept;

}  // namespace ulie::server
