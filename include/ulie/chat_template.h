// SPDX-License-Identifier: Apache-2.0
// ulie/chat_template.h: renders a model's Jinja chat template the way Hugging Face
// transformers' apply_chat_template does, with step, output and time limits (ADR-0020).
//
// The engine behind it is minijinja inside the Rust tokenizer shim: a new dependency that is
// pending Santhosh's decision on RFC-0001 (docs/rfcs/0001-chat-template-engine.md).
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "ulie/status.h"

// The shim's handle type (src/tokenizer/shim/ulie_tok.h); opaque here.
struct UlieChatTemplate;

namespace ulie::tokenizer {

// One chat message with plain text content. Richer messages (tool calls, reasoning, content
// parts) go through ChatTemplate::render_json.
struct ChatMessage {
    std::string role;
    std::string content;
};

// The named special tokens transformers passes to every template (special_tokens_map); a token
// the model does not define stays unset and is undefined in the template.
struct ChatSpecialTokens {
    std::optional<std::string> bos_token;
    std::optional<std::string> eos_token;
    std::optional<std::string> unk_token;
    std::optional<std::string> sep_token;
    std::optional<std::string> pad_token;
    std::optional<std::string> cls_token;
    std::optional<std::string> mask_token;
};

// Per-render limits (ADR-0020). Each must be greater than zero.
struct ChatTemplateLimits {
    // minijinja fuel: about one unit per instruction plus one per 64 bytes the template creates,
    // so it bounds both steps and memory. A Qwen3 render of a short chat needs a few thousand.
    std::uint64_t max_steps = 2'000'000;
    std::uint64_t max_output_bytes = std::uint64_t{8} << 20U;  // 8 MiB
    std::chrono::milliseconds max_time{2000};
};

struct ChatRenderOptions {
    bool add_generation_prompt = true;
    // A JSON object of extra template variables, like transformers' **kwargs:
    // {"enable_thinking": false, "date_string": "26 Jul 2024"}. Empty means none. Keys here
    // override the special tokens; "messages" is not allowed.
    std::string extra_args_json;
    // Fixes the clock strftime_now() uses (seconds since 1970, UTC); unset means the system clock.
    std::optional<std::int64_t> fixed_now_unix_seconds;
    ChatTemplateLimits limits;
};

// A compiled chat template. Templates come only from the model's files, never from requests.
// Immutable after loading; render() may be called from several threads.
class ChatTemplate {
public:
    // Loads the template the way transformers does: `chat_template.jinja` in `model_dir` if it
    // exists, else the "chat_template" field of `tokenizer_config.json` (a string, or a list of
    // {name, template} from which "default" is used). Special tokens come from
    // tokenizer_config.json. NotFound when the model has no chat template.
    static Result<ChatTemplate> from_model_dir(const std::filesystem::path& model_dir);
    // Compiles `source` directly (tests and tools). ParseError when it does not compile.
    static Result<ChatTemplate> from_source(std::string_view source, ChatSpecialTokens tokens = {});

    ChatTemplate(ChatTemplate&&) noexcept = default;
    ChatTemplate& operator=(ChatTemplate&&) noexcept = default;
    ChatTemplate(const ChatTemplate&) = delete;
    ChatTemplate& operator=(const ChatTemplate&) = delete;
    ~ChatTemplate() = default;

    // Renders plain text messages. Errors: InvalidArgument (the template raised, for example on
    // roles that do not alternate, or a bad option), ResourceExhausted (a limit was hit).
    [[nodiscard]] Result<std::string> render(std::span<const ChatMessage> messages,
                                             const ChatRenderOptions& options = {}) const;
    // Renders messages given as a JSON array of objects (OpenAI-style; tool_calls, content parts).
    // reasoning_content is filled from "thinking" or "reasoning" as transformers does.
    [[nodiscard]] Result<std::string> render_json(std::string_view messages_json,
                                                  const ChatRenderOptions& options = {}) const;

    [[nodiscard]] const std::string& source() const noexcept { return source_; }

    [[nodiscard]] const ChatSpecialTokens& special_tokens() const noexcept { return tokens_; }

private:
    struct Deleter {
        void operator()(UlieChatTemplate* tmpl) const noexcept;
    };

    ChatTemplate(UlieChatTemplate* handle, std::string source, ChatSpecialTokens tokens);

    std::unique_ptr<UlieChatTemplate, Deleter> handle_;
    std::string source_;
    ChatSpecialTokens tokens_;
};

}  // namespace ulie::tokenizer
