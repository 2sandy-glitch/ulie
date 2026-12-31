// SPDX-License-Identifier: Apache-2.0
// chat_template_test.cpp: ulie::tokenizer::ChatTemplate: transformers-compatible environment
// (trim/lstrip blocks, Python methods, tojson, raise_exception, strftime_now), loading from a
// model folder, and the step, output and time limits of ADR-0020.

#include "ulie/chat_template.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "loader_test_util.h"
#include "ulie/log.h"
#include "ulie_tok.h"

namespace {

using ulie::ErrorCode;
using ulie::tokenizer::ChatMessage;
using ulie::tokenizer::ChatRenderOptions;
using ulie::tokenizer::ChatSpecialTokens;
using ulie::tokenizer::ChatTemplate;

ChatTemplate compile(std::string_view source, ChatSpecialTokens tokens = {}) {
    auto t = ChatTemplate::from_source(source, std::move(tokens));
    EXPECT_TRUE(t.ok()) << t.status().to_string();
    return std::move(t).value();
}

const std::vector<ChatMessage> kChat = {{"system", "Be brief."}, {"user", "Hi"}};

// A ChatML template written with the whitespace control habits of real HF templates.
constexpr std::string_view kChatMl = R"({%- for message in messages %}
    {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}
)";

TEST(ChatTemplate, RendersChatMl) {
    const ChatTemplate t = compile(kChatMl);
    auto out = t.render(kChat);
    ASSERT_TRUE(out.ok()) << out.status().to_string();
    EXPECT_EQ(*out,
              "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
              "<|im_start|>assistant\n");
    ChatRenderOptions no_prompt;
    no_prompt.add_generation_prompt = false;
    EXPECT_EQ(t.render(kChat, no_prompt).value(),
              "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n");
}

TEST(ChatTemplate, TrimAndLstripBlocksLikeTransformers) {
    // trim_blocks drops the newline after a block tag; lstrip_blocks drops the indent before it.
    const ChatTemplate t = compile("A\n  {% if true %}\nB\n  {% endif %}\nC");
    EXPECT_EQ(t.render({}).value(), "A\nB\nC");
}

TEST(ChatTemplate, GenerationTagRendersItsBody) {
    // transformers' {% generation %} tag (AssistantTracker) only marks assistant text.
    const ChatTemplate t = compile("A\n{%- generation %}\nB{% endgeneration %}\nC");
    EXPECT_EQ(t.render({}).value(), "ABC");
}

TEST(ChatTemplate, SpecialTokensAndExtraArgs) {
    ChatSpecialTokens tokens;
    tokens.bos_token = "<s>";
    tokens.eos_token = "</s>";
    const ChatTemplate t = compile(
        "{{ bos_token }}|{{ eos_token }}|{{ pad_token is defined }}|{{ enable_thinking }}|"
        "{{ tools is none }}|{{ documents is none }}",
        tokens);
    ChatRenderOptions opts;
    opts.extra_args_json = R"({"enable_thinking": false})";
    EXPECT_EQ(t.render(kChat, opts).value(), "<s>|</s>|False|False|True|True");
    // Extra args override the special tokens, as **kwargs do in transformers.
    opts.extra_args_json = R"({"bos_token": "B"})";
    EXPECT_EQ(t.render(kChat, opts).value().substr(0, 2), "B|");
}

TEST(ChatTemplate, BadExtraArgsAreInvalidArgument) {
    const ChatTemplate t = compile("x");
    ChatRenderOptions opts;
    for (const char* bad : {"[1]", R"({"messages": []})"}) {
        opts.extra_args_json = bad;
        auto r = t.render(kChat, opts);
        ASSERT_FALSE(r.ok()) << bad;
        EXPECT_EQ(r.status().code(), ErrorCode::kInvalidArgument) << bad;
    }
    opts.extra_args_json = "{not json";
    EXPECT_EQ(t.render(kChat, opts).status().code(), ErrorCode::kParseError);
}

TEST(ChatTemplate, PythonStringMethods) {
    const ChatTemplate t = compile(
        "{{ '  a b  '.strip() }}|{{ 'x\\n\\n'.rstrip('\\n') }}|{{ "
        "'a</think>b'.split('</think>')[-1] }}"
        "|{{ 'abc'.startswith('ab') }}|{{ 'abc'.endswith('bc') }}|{{ messages[::-1][0].role }}");
    EXPECT_EQ(t.render(kChat).value(), "a b|x|b|True|True|user");
}

TEST(ChatTemplate, ToJsonMatchesPythonJsonDumps) {
    const ChatTemplate t = compile("{{ tools[0] | tojson }}\n{{ tools[0] | tojson(indent=2) }}");
    ChatRenderOptions opts;
    opts.extra_args_json =
        R"({"tools": [{"name": "f<&>", "n": 1, "x": 1.5, "ok": true, "none": null, "s": "தமிழ்\n", "e": [], "o": {}}]})";
    EXPECT_EQ(
        t.render(kChat, opts).value(),
        R"({"name": "f<&>", "n": 1, "x": 1.5, "ok": true, "none": null, "s": "தமிழ்\n", "e": [], "o": {}})"
        "\n"
        "{\n  \"name\": \"f<&>\",\n  \"n\": 1,\n  \"x\": 1.5,\n  \"ok\": true,\n"
        "  \"none\": null,\n  \"s\": \"தமிழ்\\n\",\n  \"e\": [],\n  \"o\": {}\n}");
}

TEST(ChatTemplate, RaiseExceptionIsAnError) {
    const ChatTemplate t = compile(
        "{% if messages[0].role != 'user' %}{{ raise_exception('roles must alternate') }}{% endif "
        "%}");
    auto r = t.render(kChat);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kInvalidArgument);
    EXPECT_NE(r.status().message().find("roles must alternate"), std::string_view::npos);
}

TEST(ChatTemplate, StrftimeNowUsesTheFixedClock) {
    const ChatTemplate t = compile("{{ strftime_now('%d %b %Y') }}");
    ChatRenderOptions opts;
    opts.fixed_now_unix_seconds = 1'721'952'000;  // 2024-07-26 00:00:00 UTC
    EXPECT_EQ(t.render(kChat, opts).value(), "26 Jul 2024");
    // Without a fixed clock it still renders a date.
    EXPECT_TRUE(t.render(kChat).ok());
}

TEST(ChatTemplate, RenderJsonKeepsRichMessagesAndAliasesReasoning) {
    const ChatTemplate t = compile(
        "{% for m in messages %}{{ m.role }}:{{ m.reasoning_content }}:{{ "
        "m.tool_calls[0].function.name "
        "if m.tool_calls else '' }};{% endfor %}");
    auto out = t.render_json(
        R"([{"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "thinking": "hmm",
             "tool_calls": [{"type": "function", "function": {"name": "get", "arguments": {}}}]}])");
    ASSERT_TRUE(out.ok()) << out.status().to_string();
    EXPECT_EQ(*out, "user::;assistant:hmm:get;");
    EXPECT_EQ(t.render_json(R"({"role": "user"})").status().code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(t.render_json("[1, 2]").status().code(), ErrorCode::kInvalidArgument);
}

TEST(ChatTemplate, BadSourceIsParseError) {
    auto r = ChatTemplate::from_source("{% for x in %}");
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kParseError);
    auto unclosed = ChatTemplate::from_source("{% if true %}never closed");
    EXPECT_EQ(unclosed.status().code(), ErrorCode::kParseError);
}

TEST(ChatTemplate, RuntimeErrorIsInvalidArgument) {
    const ChatTemplate t = compile("{{ 1 + messages }}");
    EXPECT_EQ(t.render(kChat).status().code(), ErrorCode::kInvalidArgument);
}

// ---- Limits (ADR-0020)
// ---------------------------------------------------------------------------

TEST(ChatTemplateLimits, EndlessLoopHitsTheStepLimit) {
    const ChatTemplate t = compile(
        "{% for i in range(100000) %}{% for j in range(100000) %}{% if j == -1 %}x{% endif %}"
        "{% endfor %}{% endfor %}");
    ChatRenderOptions opts;
    opts.limits.max_steps = 100'000;
    opts.limits.max_time = std::chrono::seconds(60);
    const auto start = std::chrono::steady_clock::now();
    auto r = t.render(kChat, opts);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kResourceExhausted);
    EXPECT_NE(r.status().message().find("step limit"), std::string_view::npos)
        << r.status().message();
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(10));
}

TEST(ChatTemplateLimits, HugeAllocationIsRefusedBeforeItHappens) {
    // "x" * 10^12 would need a terabyte; minijinja checks the fuel before allocating.
    const ChatTemplate t = compile("{{ 'x' * 1000000000000 }}");
    auto r = t.render(kChat);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kResourceExhausted);
}

TEST(ChatTemplateLimits, HugeOutputHitsTheByteLimit) {
    const ChatTemplate t = compile("{% for i in range(100000) %}0123456789{% endfor %}");
    ChatRenderOptions opts;
    opts.limits.max_output_bytes = 50'000;
    opts.limits.max_steps = 1'000'000'000;
    auto r = t.render(kChat, opts);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kResourceExhausted);
    EXPECT_NE(r.status().message().find("output passed the limit of 50000 bytes"),
              std::string_view::npos)
        << r.status().message();
    // Just under the limit passes.
    opts.limits.max_output_bytes = 1'000'000;
    auto ok = t.render(kChat, opts);
    ASSERT_TRUE(ok.ok()) << ok.status().to_string();
    EXPECT_EQ(ok->size(), 1'000'000U);
}

TEST(ChatTemplateLimits, SlowRenderHitsTheTimeLimit) {
    // About 10^7 small writes: far more than 1 ms of work on any machine.
    const ChatTemplate t = compile(
        "{% for i in range(100000) %}{% for j in range(100) %}{{ j }}{% endfor %}{% endfor %}");
    ChatRenderOptions opts;
    opts.limits.max_time = std::chrono::milliseconds(1);
    opts.limits.max_steps = std::uint64_t{1} << 50U;
    opts.limits.max_output_bytes = std::uint64_t{1} << 40U;
    const auto start = std::chrono::steady_clock::now();
    auto r = t.render(kChat, opts);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kResourceExhausted);
    EXPECT_NE(r.status().message().find("time limit of 1 ms"), std::string_view::npos)
        << r.status().message();
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(5));
}

TEST(ChatTemplateLimits, HugeTimeLimitMeansNoDeadline) {
    const ChatTemplate t = compile("x");
    ChatRenderOptions opts;
    opts.limits.max_time = std::chrono::milliseconds::max();
    auto r = t.render(kChat, opts);
    ASSERT_TRUE(r.ok()) << r.status().to_string();
    EXPECT_EQ(*r, "x");
}

TEST(ChatTemplateLimits, DeeplyNestedMessagesAreRejected) {
    const ChatTemplate t = compile("x");
    const std::string deep = R"([{"role": "user", "content": )" + std::string(100'000, '[') +
                             std::string(100'000, ']') + "}]";
    auto r = t.render_json(deep);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kInvalidArgument);
    EXPECT_NE(r.status().message().find("nested"), std::string_view::npos);
}

TEST(ChatTemplateLimits, ZeroLimitsAreRejected) {
    const ChatTemplate t = compile("x");
    ChatRenderOptions opts;
    opts.limits.max_steps = 0;
    EXPECT_EQ(t.render(kChat, opts).status().code(), ErrorCode::kInvalidArgument);
    opts = {};
    opts.limits.max_time = std::chrono::milliseconds(0);
    EXPECT_EQ(t.render(kChat, opts).status().code(), ErrorCode::kInvalidArgument);
}

// ---- Loading from a model folder
// ------------------------------------------------------------------

class ChatTemplateModelDir : public ::testing::Test {
protected:
    void write(const std::string& name, std::string_view content) const {
        std::ofstream out(dir_ / name, std::ios::binary);
        out << content;
    }

    // Per test and per process, so two ctest runs on one machine do not share the folder.
    ulie::loader::testing::TempDir temp_;
    std::filesystem::path dir_ = temp_.path();
};

TEST_F(ChatTemplateModelDir, ReadsTokenizerConfigString) {
    write("tokenizer_config.json",
          R"({"bos_token": {"__type": "AddedToken", "content": "<s>"}, "eos_token": "</s>",
              "pad_token": null, "chat_template": "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}"})");
    auto t = ChatTemplate::from_model_dir(dir_);
    ASSERT_TRUE(t.ok()) << t.status().to_string();
    EXPECT_EQ(t->special_tokens().bos_token, "<s>");
    EXPECT_EQ(t->special_tokens().pad_token, std::nullopt);
    EXPECT_EQ(t->render(kChat).value(), "<s>Be brief.</s>");
}

TEST_F(ChatTemplateModelDir, JinjaFileWinsOverConfig) {
    write("tokenizer_config.json", R"({"eos_token": "E", "chat_template": "from-config"})");
    write("chat_template.jinja", "from-file {{ eos_token }}\n");
    auto t = ChatTemplate::from_model_dir(dir_);
    ASSERT_TRUE(t.ok()) << t.status().to_string();
    // Like Jinja, a single trailing newline of the source is dropped.
    EXPECT_EQ(t->render(kChat).value(), "from-file E");
}

TEST_F(ChatTemplateModelDir, NamedTemplateListUsesDefault) {
    write(
        "tokenizer_config.json",
        R"({"chat_template": [{"name": "tool_use", "template": "T"}, {"name": "default", "template": "D"}]})");
    auto t = ChatTemplate::from_model_dir(dir_);
    ASSERT_TRUE(t.ok()) << t.status().to_string();
    EXPECT_EQ(t->render(kChat).value(), "D");
}

TEST_F(ChatTemplateModelDir, CustomTokenizerClassIsLoggedOnce) {
    std::string lines;
    ulie::LogOptions options;
    options.sink = [&](std::string_view line) {
        lines += line;
    };
    ulie::global_logger().configure(options);
    write("tokenizer_config.json",
          R"({"auto_map": {"AutoTokenizer": ["t.T", null]}, "chat_template": "x"})");
    auto t = ChatTemplate::from_model_dir(dir_);
    const std::string with_auto_map = std::exchange(lines, "");
    write("tokenizer_config.json", R"({"chat_template": "x"})");
    auto plain = ChatTemplate::from_model_dir(dir_);
    ulie::global_logger().configure(ulie::LogOptions{});

    ASSERT_TRUE(t.ok() && plain.ok());
    EXPECT_EQ(t->render(kChat).value(), "x");
    const std::size_t first = with_auto_map.find("auto_map");
    ASSERT_NE(first, std::string::npos) << with_auto_map;
    EXPECT_NE(with_auto_map.find("\"level\":\"warn"), std::string::npos) << with_auto_map;
    EXPECT_EQ(with_auto_map.find("auto_map", first + 1), std::string::npos) << with_auto_map;
    EXPECT_EQ(lines, "");
}

TEST_F(ChatTemplateModelDir, MissingTemplateIsNotFound) {
    write("tokenizer_config.json", R"({"eos_token": "E"})");
    EXPECT_EQ(ChatTemplate::from_model_dir(dir_).status().code(), ErrorCode::kNotFound);
    EXPECT_EQ(ChatTemplate::from_model_dir(dir_ / "nope").status().code(), ErrorCode::kNotFound);
    write("tokenizer_config.json", "{broken");
    EXPECT_EQ(ChatTemplate::from_model_dir(dir_).status().code(), ErrorCode::kParseError);
}

// ---- The C shim directly ------------------------------------------------------------------------

TEST(ChatShimFfi, NullArgumentsAreErrors) {
    UlieChatTemplate* tmpl = nullptr;
    EXPECT_EQ(ulie_chat_template_create(nullptr, 3, &tmpl), ULIE_TOK_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(ulie_chat_template_create("x", 1, nullptr), ULIE_TOK_ERR_INVALID_ARGUMENT);
    ASSERT_EQ(ulie_chat_template_create("x", 1, &tmpl), ULIE_TOK_OK);
    UlieTokString out{};
    const UlieChatRenderLimits limits{1000, 1000, 1000};
    EXPECT_EQ(ulie_chat_template_render(nullptr, "{}", 2, &limits, -1, &out),
              ULIE_TOK_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(ulie_chat_template_render(tmpl, "{}", 2, nullptr, -1, &out),
              ULIE_TOK_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(ulie_chat_template_render(tmpl, "{}", 2, &limits, -1, nullptr),
              ULIE_TOK_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(ulie_chat_template_render(tmpl, "[]", 2, &limits, -1, &out),
              ULIE_TOK_ERR_INVALID_ARGUMENT);
    ASSERT_EQ(ulie_chat_template_render(tmpl, "{}", 2, &limits, -1, &out), ULIE_TOK_OK);
    EXPECT_EQ(std::string(out.data, out.len), "x");
    ulie_tok_string_free(&out);
    ulie_chat_template_free(tmpl);
    ulie_chat_template_free(nullptr);
}

}  // namespace
