// SPDX-License-Identifier: Apache-2.0
// server/text/hf_text_codec.h: the TextCodec of a real model: its tokenizer.json and chat template.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "server/text/text_codec.h"
#include "ulie/chat_template.h"
#include "ulie/status.h"
#include "ulie/tokenizer.h"

namespace ulie::server {

class HfTextCodec final : public TextCodec {
public:
    // Loads tokenizer.json and the chat template from `model_dir`. A model without a chat
    // template still loads; its chat requests get kNotFound from render_chat().
    static Result<std::unique_ptr<HfTextCodec>> load(const std::filesystem::path& model_dir);

    HfTextCodec(tokenizer::Tokenizer tok, std::optional<tokenizer::ChatTemplate> tmpl)
        : tok_(std::move(tok)), template_(std::move(tmpl)) {}

    [[nodiscard]] Result<std::string> render_chat(const std::vector<ChatTurn>& messages,
                                                  const ChatEncodeOptions& options) const override;

    [[nodiscard]] Result<std::vector<TokenId>> encode(std::string_view text,
                                                      bool add_special) const override {
        return tok_.encode(text, add_special);
    }

    [[nodiscard]] std::size_t min_tokens(std::string_view text) const noexcept override {
        return tok_.min_tokens(text);
    }

    [[nodiscard]] std::unique_ptr<TokenDecoder> make_decoder() const override;

    [[nodiscard]] Result<std::string> token_bytes(TokenId id) const override {
        return tok_.token_bytes(id);
    }

    [[nodiscard]] std::int32_t vocab_size() const noexcept override { return tok_.vocab_size(); }

    [[nodiscard]] const tokenizer::Tokenizer& tokenizer() const noexcept { return tok_; }

private:
    tokenizer::Tokenizer tok_;
    std::optional<tokenizer::ChatTemplate> template_;
};

}  // namespace ulie::server
