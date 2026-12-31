// SPDX-License-Identifier: Apache-2.0
// chat_template.cpp: ulie::tokenizer::ChatTemplate. Loads the template from the model's files and
// builds the same render context transformers' apply_chat_template does; the shim renders it.

#include "ulie/chat_template.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "shim_bridge.h"
#include "ulie/log.h"
#include "ulie_tok.h"

namespace ulie::tokenizer {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;
using detail::OwnedString;
using detail::shim_status;

namespace {

// Largest files read here. A model folder is untrusted input, so no file is read without a limit.
// The shim refuses a template source over 64 KiB with a clearer message, so this limit is wider.
// tokenizer_config.json also lists the added tokens: about 1 MB for models with many.
constexpr std::uintmax_t kMaxTemplateFileBytes = std::uintmax_t{1} << 20U;  // 1 MiB
constexpr std::uintmax_t kMaxConfigFileBytes = std::uintmax_t{16} << 20U;   // 16 MiB

Result<std::string> read_file(const fs::path& path, std::uintmax_t max_bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return Status::io_error("cannot read " + path.string());
    }
    // Counts what is read instead of asking for the size: that also holds for a pipe or a file that
    // grows.
    std::string text;
    std::array<char, 65536> block{};
    while (in.read(block.data(), block.size()) || in.gcount() > 0) {
        text.append(block.data(), static_cast<std::size_t>(in.gcount()));
        if (text.size() > max_bytes) {
            return Status::parse_error(path.string() + " is larger than " +
                                       std::to_string(max_bytes) + " bytes");
        }
    }
    return text;
}

Result<Json> parse_json(std::string_view text, std::string_view what) {
    Json j = Json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (j.is_discarded()) {
        return Status::parse_error(std::string(what) + " is not valid JSON");
    }
    return j;
}

// A special token in tokenizer_config.json: "text", null, or {"__type": "AddedToken", "content":
// ...}.
std::optional<std::string> token_text(const Json& config, const char* key) {
    const auto it = config.find(key);
    if (it == config.end()) {
        return std::nullopt;
    }
    if (it->is_string()) {
        return it->get<std::string>();
    }
    if (it->is_object()) {
        const auto content = it->find("content");
        if (content != it->end() && content->is_string()) {
            return content->get<std::string>();
        }
    }
    return std::nullopt;
}

// transformers copies a message's reasoning to both "thinking" and "reasoning_content", taking the
// first set one of reasoning_content, thinking, reasoning (_alias_reasoning_fields).
Json alias_reasoning(const Json& message) {
    const Json* reasoning = nullptr;
    for (const char* key : {"reasoning_content", "thinking", "reasoning"}) {
        const auto it = message.find(key);
        if (it != message.end() && !it->is_null()) {
            reasoning = &*it;
            break;
        }
    }
    if (reasoning == nullptr) {
        return message;
    }
    // Same key order as Python's {"thinking": r, **message, "reasoning_content": r}.
    Json out = Json::object();
    out["thinking"] = *reasoning;
    for (const auto& [key, value] : message.items()) {
        out[key] = value;
    }
    out["reasoning_content"] = *reasoning;
    return out;
}

// Deepest nesting the render context may have. serde_json in the shim stops at 128 levels; the
// cap here keeps a hostile message from making Json::dump() recurse deeply.
constexpr std::size_t kMaxJsonDepth = 64;

// Nesting depth of `j`, without recursion.
std::size_t json_depth(const Json& j) {
    std::size_t deepest = 0;
    std::vector<std::pair<const Json*, std::size_t>> stack{{&j, 1}};
    while (!stack.empty()) {
        const auto [node, depth] = stack.back();
        stack.pop_back();
        deepest = std::max(deepest, depth);
        if (node->is_structured() && depth <= kMaxJsonDepth) {
            for (const auto& child : *node) {
                stack.emplace_back(&child, depth + 1);
            }
        }
    }
    return deepest;
}

void add_token(Json& ctx, const char* name, const std::optional<std::string>& value) {
    if (value.has_value()) {
        ctx[name] = *value;
    }
}

}  // namespace

void ChatTemplate::Deleter::operator()(UlieChatTemplate* tmpl) const noexcept {
    ulie_chat_template_free(tmpl);
}

ChatTemplate::ChatTemplate(UlieChatTemplate* handle, std::string source, ChatSpecialTokens tokens)
    : handle_(handle), source_(std::move(source)), tokens_(std::move(tokens)) {
}

Result<ChatTemplate> ChatTemplate::from_source(std::string_view source, ChatSpecialTokens tokens) {
    UlieChatTemplate* handle = nullptr;
    ULIE_RETURN_IF_ERROR(
        shim_status(ulie_chat_template_create(source.data(), source.size(), &handle),
                    "cannot load chat template"));
    return ChatTemplate(handle, std::string(source), std::move(tokens));
}

Result<ChatTemplate> ChatTemplate::from_model_dir(const fs::path& model_dir) {
    std::error_code ec;
    if (!fs::is_directory(model_dir, ec)) {
        return Status::not_found("model folder " + model_dir.string() + " does not exist");
    }
    const fs::path config_path = model_dir / "tokenizer_config.json";
    Json config = Json::object();
    if (fs::exists(config_path, ec)) {
        ULIE_ASSIGN_OR_RETURN(const std::string text, read_file(config_path, kMaxConfigFileBytes));
        ULIE_ASSIGN_OR_RETURN(config, parse_json(text, config_path.string()));
        if (!config.is_object()) {
            return Status::parse_error(config_path.string() + " is not a JSON object");
        }
    }
    if (config.contains("auto_map")) {
        global_logger().warn("tokenizer",
                             "the model names its own tokenizer class (auto_map); ULIE runs no "
                             "code of a model and uses tokenizer.json as it is, so token ids may "
                             "differ",
                             {{"file", config_path.string()}});
    }
    ChatSpecialTokens tokens;
    tokens.bos_token = token_text(config, "bos_token");
    tokens.eos_token = token_text(config, "eos_token");
    tokens.unk_token = token_text(config, "unk_token");
    tokens.sep_token = token_text(config, "sep_token");
    tokens.pad_token = token_text(config, "pad_token");
    tokens.cls_token = token_text(config, "cls_token");
    tokens.mask_token = token_text(config, "mask_token");

    // transformers: chat_template.jinja, when present, replaces the config field.
    const fs::path jinja_path = model_dir / "chat_template.jinja";
    if (fs::exists(jinja_path, ec)) {
        ULIE_ASSIGN_OR_RETURN(const std::string source,
                              read_file(jinja_path, kMaxTemplateFileBytes));
        return from_source(source, std::move(tokens));
    }
    const auto field = config.find("chat_template");
    if (field != config.end() && field->is_string()) {
        return from_source(field->get<std::string>(), std::move(tokens));
    }
    if (field != config.end() && field->is_array()) {
        for (const auto& entry : *field) {
            if (entry.is_object() && entry.value("name", "") == "default" &&
                entry.contains("template") && entry["template"].is_string()) {
                return from_source(entry["template"].get<std::string>(), std::move(tokens));
            }
        }
    }
    return Status::not_found("model in " + model_dir.string() +
                             " has no chat template (no chat_template.jinja and no "
                             "\"chat_template\" in tokenizer_config.json)");
}

Result<std::string> ChatTemplate::render(std::span<const ChatMessage> messages,
                                         const ChatRenderOptions& options) const {
    Json array = Json::array();
    for (const auto& m : messages) {
        array.push_back(Json{{"role", m.role}, {"content", m.content}});
    }
    return render_json(array.dump(), options);
}

Result<std::string> ChatTemplate::render_json(std::string_view messages_json,
                                              const ChatRenderOptions& options) const {
    ULIE_ASSIGN_OR_RETURN(const Json messages, parse_json(messages_json, "chat messages"));
    if (!messages.is_array()) {
        return Status::invalid_argument("chat messages must be a JSON array of objects");
    }
    if (json_depth(messages) > kMaxJsonDepth - 2) {
        return Status::invalid_argument("chat messages are nested more than " +
                                        std::to_string(kMaxJsonDepth - 2) + " levels deep");
    }
    Json aliased = Json::array();
    for (const auto& m : messages) {
        if (!m.is_object()) {
            return Status::invalid_argument("every chat message must be a JSON object");
        }
        aliased.push_back(alias_reasoning(m));
    }

    // The keyword arguments transformers passes to render(): messages, tools, documents,
    // add_generation_prompt, then special_tokens_map overwritten by **kwargs.
    Json ctx = Json::object();
    ctx["messages"] = std::move(aliased);
    ctx["tools"] = nullptr;
    ctx["documents"] = nullptr;
    ctx["add_generation_prompt"] = options.add_generation_prompt;
    add_token(ctx, "bos_token", tokens_.bos_token);
    add_token(ctx, "eos_token", tokens_.eos_token);
    add_token(ctx, "unk_token", tokens_.unk_token);
    add_token(ctx, "sep_token", tokens_.sep_token);
    add_token(ctx, "pad_token", tokens_.pad_token);
    add_token(ctx, "cls_token", tokens_.cls_token);
    add_token(ctx, "mask_token", tokens_.mask_token);
    if (!options.extra_args_json.empty()) {
        ULIE_ASSIGN_OR_RETURN(const Json extra,
                              parse_json(options.extra_args_json, "extra template arguments"));
        if (!extra.is_object()) {
            return Status::invalid_argument("extra template arguments must be a JSON object");
        }
        if (json_depth(extra) > kMaxJsonDepth - 1) {
            return Status::invalid_argument("extra template arguments are nested too deeply");
        }
        if (extra.contains("messages")) {
            return Status::invalid_argument("extra template arguments cannot set \"messages\"");
        }
        for (const auto& [key, value] : extra.items()) {
            ctx[key] = value;
        }
    }

    const ChatTemplateLimits& limits = options.limits;
    if (limits.max_time.count() <= 0) {
        return Status::invalid_argument("chat template time limit must be > 0 ms");
    }
    if (options.fixed_now_unix_seconds.has_value() && *options.fixed_now_unix_seconds < 0) {
        return Status::invalid_argument("fixed_now_unix_seconds must be >= 0");
    }
    const UlieChatRenderLimits raw_limits{limits.max_steps, limits.max_output_bytes,
                                          static_cast<std::uint64_t>(limits.max_time.count())};
    const std::string context = ctx.dump();
    OwnedString out;
    ULIE_RETURN_IF_ERROR(shim_status(
        ulie_chat_template_render(handle_.get(), context.data(), context.size(), &raw_limits,
                                  options.fixed_now_unix_seconds.value_or(-1), out.out()),
        "chat template render failed"));
    return out.str();
}

}  // namespace ulie::tokenizer
