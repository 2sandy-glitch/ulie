// SPDX-License-Identifier: Apache-2.0
// hf_text_codec.cpp: tokenizer + chat template behind the TextCodec interface.

#include "server/text/hf_text_codec.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "server/text/text_codec.h"
#include "ulie/chat_template.h"
#include "ulie/status.h"
#include "ulie/tokenizer.h"

namespace ulie::server {

namespace {

class HfDecoder final : public TokenDecoder {
public:
    explicit HfDecoder(const tokenizer::Tokenizer& tok) : decoder_(tok, /*skip_special=*/true) {}

    Result<std::string> push(TokenId id) override { return decoder_.push(id); }

    Result<std::string> finish() override { return decoder_.finish(); }

private:
    tokenizer::StreamingDecoder decoder_;
};

}  // namespace

Result<std::unique_ptr<HfTextCodec>> HfTextCodec::load(const std::filesystem::path& model_dir) {
    ULIE_ASSIGN_OR_RETURN(tokenizer::Tokenizer tok,
                          tokenizer::Tokenizer::open(model_dir / "tokenizer.json"));
    std::optional<tokenizer::ChatTemplate> tmpl;
    Result<tokenizer::ChatTemplate> loaded = tokenizer::ChatTemplate::from_model_dir(model_dir);
    if (loaded.ok()) {
        tmpl.emplace(std::move(loaded).value());
    } else if (loaded.status().code() != ErrorCode::kNotFound) {
        return loaded.status();
    }
    return std::make_unique<HfTextCodec>(std::move(tok), std::move(tmpl));
}

Result<std::vector<TokenId>> HfTextCodec::encode_prompt(std::string_view text) const {
    return tok_.encode(text, /*add_special=*/true);
}

Result<std::vector<TokenId>> HfTextCodec::encode_chat(const std::vector<ChatTurn>& messages,
                                                      const ChatEncodeOptions& options) const {
    if (!template_.has_value()) {
        return Status::not_found("this model has no chat template; use /v1/completions");
    }
    std::vector<tokenizer::ChatMessage> plain;
    plain.reserve(messages.size());
    for (const ChatTurn& m : messages) {
        plain.push_back({.role = m.role, .content = m.content});
    }
    tokenizer::ChatRenderOptions render;
    render.add_generation_prompt = true;
    if (options.enable_thinking.has_value()) {
        render.extra_args_json =
            nlohmann::json{{"enable_thinking", *options.enable_thinking}}.dump();
    }
    ULIE_ASSIGN_OR_RETURN(const std::string text, template_->render(plain, render));
    return tok_.encode(text, /*add_special=*/false);
}

std::unique_ptr<TokenDecoder> HfTextCodec::make_decoder() const {
    return std::make_unique<HfDecoder>(tok_);
}

}  // namespace ulie::server
