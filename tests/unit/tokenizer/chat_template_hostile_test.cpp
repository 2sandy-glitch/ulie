// SPDX-License-Identifier: Apache-2.0
// chat_template_hostile_test.cpp: chat templates that try to crash the process or to pass a render
// limit (ADR-0020). A model folder is untrusted input: every one of these must end in an error
// Status, in time. Also the `iterable` test, which has to agree with Jinja2.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "loader_test_util.h"
#include "ulie/chat_template.h"

namespace {

using ulie::ErrorCode;
using ulie::tokenizer::ChatMessage;
using ulie::tokenizer::ChatRenderOptions;
using ulie::tokenizer::ChatTemplate;

const std::vector<ChatMessage> kChat = {{"user", "Hi"}};

std::string repeat(std::string_view text, int count) {
    std::string out;
    out.reserve(text.size() * static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        out += text;
    }
    return out;
}

// A list that holds itself twice, `count` times over: 2^count values in a few bytes of template.
std::string doubled(int count) {
    return "{% set x = [1] %}" + repeat("{% set x = [x, x] %}", count);
}

// Runs `body` 100,000 times (range() itself is limited to 100,000 items).
std::string many_times(std::string_view body) {
    return "{% set ns = namespace(x=[1]) %}{% for i in range(100000) %}" + std::string(body) +
           "{% endfor %}";
}

const std::string kCycle = "{% set ns = namespace() %}{% set ns.x = ns %}";
const std::string kTwoCycles = kCycle + "{% set nt = namespace() %}{% set nt.x = nt %}";

struct Hostile {
    std::string name;
    std::string source;
    ErrorCode code;
};

std::ostream& operator<<(std::ostream& os, const Hostile& h) {
    return os << h.name;
}

// The error of loading and rendering the template with the default limits, as "" (as expected) or
// as a description of what went wrong.
std::string problem_with(const Hostile& h) {
    const auto start = std::chrono::steady_clock::now();
    auto t = ChatTemplate::from_source(h.source);
    const ulie::Status status = t.ok() ? t->render(kChat).status() : t.status();
    const auto elapsed = std::chrono::steady_clock::now() - start;
    if (status.ok()) {
        return "no error";
    }
    if (status.code() != h.code) {
        return "wrong error: " + status.to_string();
    }
    // The time limit is 2 s; the rest is room for a busy machine and sanitizers.
    if (elapsed > std::chrono::seconds(6)) {
        return "took " + std::to_string(std::chrono::duration<double>(elapsed).count()) + " s";
    }
    return "";
}

class ChatTemplateHostile : public ::testing::TestWithParam<Hostile> {};

TEST_P(ChatTemplateHostile, EndsInAnError) {
    EXPECT_EQ(problem_with(GetParam()), "");
}

std::string hostile_name(const ::testing::TestParamInfo<Hostile>& info) {
    return info.param.name;
}

// The parser, the constant folding, the code generator and the drop of the syntax tree recurse
// once per operator.
INSTANTIATE_TEST_SUITE_P(
    Compile, ChatTemplateHostile,
    ::testing::Values(
        Hostile{"UnaryMinus", "{{ " + repeat("-", 20'000) + "1 }}", ErrorCode::kParseError},
        Hostile{"UnaryMinusInMacro",
                "{% macro m(a) %}{{ " + repeat("-", 20'000) + "a }}{% endmacro %}",
                ErrorCode::kParseError},
        Hostile{"Not", "{{ " + repeat("not ", 15'000) + "x }}", ErrorCode::kParseError},
        Hostile{"Additions", "{{ 1" + repeat("+1", 20'000) + " }}", ErrorCode::kParseError},
        Hostile{"AdditionsToVariable", "{{ x" + repeat("+1", 20'000) + " }}",
                ErrorCode::kParseError},
        Hostile{"And", "{{ x" + repeat(" and 1", 10'000) + " }}", ErrorCode::kParseError},
        Hostile{"Attributes", "{{ x" + repeat(".a", 20'000) + " }}", ErrorCode::kParseError},
        Hostile{"Filters", "{{ x" + repeat("|e", 20'000) + " }}", ErrorCode::kParseError},
        Hostile{"Brackets", "{{ " + repeat("[", 30'000) + " }}", ErrorCode::kParseError},
        Hostile{"SetTarget",
                "{% set " + repeat("(", 30'000) + "a" + repeat(")", 30'000) + " = 1 %}",
                ErrorCode::kParseError},
        Hostile{"Elif", "{% if 0 %}" + repeat("{% elif 0 %}", 5'000) + "{% endif %}",
                ErrorCode::kParseError},
        Hostile{"NestedIf", repeat("{% if 1 %}", 3'000) + repeat("{% endif %}", 3'000),
                ErrorCode::kParseError}),
    hostile_name);

// A namespace that holds itself, and every way to walk it.
INSTANTIATE_TEST_SUITE_P(
    Cycle, ChatTemplateHostile,
    ::testing::Values(
        Hostile{"Print", kCycle + "{{ ns }}", ErrorCode::kInvalidArgument},
        Hostile{"ToJson", kCycle + "{{ ns|tojson }}", ErrorCode::kInvalidArgument},
        Hostile{"Concat", kCycle + "{{ ns ~ '' }}", ErrorCode::kInvalidArgument},
        Hostile{"String", kCycle + "{{ ns|string }}", ErrorCode::kInvalidArgument},
        Hostile{"Join", kCycle + "{{ [ns, ns]|join }}", ErrorCode::kInvalidArgument},
        Hostile{"Equal", kTwoCycles + "{{ ns == nt }}", ErrorCode::kInvalidArgument},
        Hostile{"In", kTwoCycles + "{{ ns in [nt] }}", ErrorCode::kInvalidArgument},
        Hostile{"DictKey", kCycle + "{{ {ns: 1} }}", ErrorCode::kInvalidArgument},
        Hostile{"Raise", kCycle + "{{ raise_exception(ns) }}", ErrorCode::kInvalidArgument},
        Hostile{"ThroughList", "{% set ns = namespace() %}{% set ns.x = [[ns]] %}{{ ns }}",
                ErrorCode::kInvalidArgument},
        Hostile{"ThroughSecondNamespace",
                "{% set ns = namespace() %}{% set nt = namespace(y=ns) %}{% set ns.x = nt %}"
                "{{ ns }}",
                ErrorCode::kInvalidArgument},
        Hostile{"ThroughSetBlock",
                "{% set ns = namespace() %}{% set ns.x | default([ns], true) %}{% endset %}"
                "{{ ns }}",
                ErrorCode::kInvalidArgument}),
    hostile_name);

// Values that get one level deeper, or one lazy step longer, per loop turn. Dropping them recurses.
INSTANTIATE_TEST_SUITE_P(
    Deep, ChatTemplateHostile,
    ::testing::Values(
        Hostile{"Lists", many_times("{% set ns.x = [[ns.x]] %}") + "{{ ns.x }}",
                ErrorCode::kResourceExhausted},
        Hostile{"ListsDropped", many_times("{% set ns.x = [[ns.x]] %}"),
                ErrorCode::kResourceExhausted},
        Hostile{"Dicts", many_times("{% set ns.x = {'a': {'b': ns.x}} %}"),
                ErrorCode::kResourceExhausted},
        Hostile{"Tuples", many_times("{% set ns.x = ((ns.x,),) %}"), ErrorCode::kResourceExhausted},
        Hostile{"Namespaces", many_times("{% set nt = namespace(x=ns.x) %}{% set ns.x = nt %}"),
                ErrorCode::kInvalidArgument},
        Hostile{"Macros",
                many_times("{% set p = ns.x %}{% macro m() %}{{ p }}{% endmacro %}"
                           "{% set ns.x = m %}"),
                ErrorCode::kInvalidArgument},
        // The value stays short, so only the steps end this one; the inner loop uses them up.
        Hostile{"LazySlices",
                many_times("{% set ns.x = (ns.x + [i])[1:] %}{% for j in range(30) %}{% endfor %}"),
                ErrorCode::kResourceExhausted},
        Hostile{"RecursiveLoop",
                "{% for x in [1] recursive %}" + repeat("{% set x = [x] %}", 2'000) +
                    "{{ loop([x]) }}{% endfor %}",
                ErrorCode::kResourceExhausted}),
    hostile_name);

// Exponential values: small in memory, endless to walk.
INSTANTIATE_TEST_SUITE_P(
    Doubled, ChatTemplateHostile,
    ::testing::Values(
        Hostile{"Print", doubled(30) + "{{ x }}", ErrorCode::kResourceExhausted},
        Hostile{"ToJson", doubled(30) + "{{ x|tojson }}", ErrorCode::kResourceExhausted},
        Hostile{"ToJsonIndent", doubled(16) + "{{ x|tojson(indent=64) }}",
                ErrorCode::kResourceExhausted},
        Hostile{"Capture", doubled(30) + "{% set y %}{{ x }}{% endset %}",
                ErrorCode::kResourceExhausted},
        Hostile{"Concat", doubled(30) + "{{ (x ~ '')|length }}", ErrorCode::kResourceExhausted},
        Hostile{"String", doubled(30) + "{{ x|string|length }}", ErrorCode::kResourceExhausted},
        Hostile{"Equal", doubled(30) + "{% set y = x %}" + doubled(30) + "{{ x == y }}",
                ErrorCode::kResourceExhausted},
        Hostile{"DictKey", doubled(30) + "{{ {x: 1}|length }}", ErrorCode::kResourceExhausted},
        Hostile{"EqualInLoop",
                doubled(16) + "{% set y = x %}" + doubled(16) +
                    "{% for i in range(100000) %}{% if x == y %}{% endif %}{% endfor %}",
                ErrorCode::kResourceExhausted}),
    hostile_name);

// ---- tojson and printing keep to the limits
// ------------------------------------------------------

ulie::Status render_status(std::string_view source, const ChatRenderOptions& opts) {
    auto t = ChatTemplate::from_source(source);
    return t.ok() ? t->render(kChat, opts).status() : t.status();
}

constexpr std::string_view kBigList = "{% set x = range(50000)|list %}";

TEST(ChatTemplateContainerLimits, OutputLimitHoldsInsideToJsonAndPrint) {
    ChatRenderOptions opts;
    opts.limits.max_output_bytes = 10'000;
    // The text never reaches the output, so only a check inside the filter can stop it.
    for (const char* use : {"{% set y = x|tojson %}", "{% set y = x|string %}",
                            "{% set y = x ~ '' %}", "{{ x|tojson }}", "{{ x }}",
                            "{{ [1]|tojson(separators=['a' * 20000, 'b']) }}{{ "
                            "[1, 2]|tojson(separators=['a' * 20000, 'b']) }}"}) {
        const ulie::Status s = render_status(std::string(kBigList) + use, opts);
        EXPECT_EQ(s.code(), ErrorCode::kResourceExhausted) << use << ": " << s.to_string();
        EXPECT_NE(s.message().find("output passed the limit of 10000 bytes"),
                  std::string_view::npos)
            << use << ": " << s.to_string();
    }
}

TEST(ChatTemplateContainerLimits, StepLimitHoldsInsideToJsonAndPrint) {
    ChatRenderOptions opts;
    opts.limits.max_time = std::chrono::minutes(5);
    // Under 100 instructions, about 300 KB of text: far more than 2000 steps of 64 bytes.
    opts.limits.max_steps = 2'000;
    opts.extra_args_json = R"({"x": [)" + repeat("1234567, ", 30'000) + "1]}";
    for (const char* use : {"{{ x|tojson }}", "{{ x }}"}) {
        const ulie::Status s = render_status(use, opts);
        EXPECT_EQ(s.code(), ErrorCode::kResourceExhausted) << use << ": " << s.to_string();
        EXPECT_NE(s.message().find("step limit of 2000"), std::string_view::npos)
            << use << ": " << s.to_string();
    }
}

TEST(ChatTemplateContainerLimits, TimeLimitHoldsInsideToJson) {
    ChatRenderOptions opts;
    opts.limits.max_time = std::chrono::milliseconds(1);
    opts.limits.max_steps = std::uint64_t{1} << 50U;
    opts.limits.max_output_bytes = std::uint64_t{1} << 40U;
    opts.extra_args_json = R"({"x": [)" + repeat("1234567, ", 200'000) + "1]}";
    const ulie::Status s = render_status("{% set y = x|tojson %}{{ y|length }}", opts);
    EXPECT_EQ(s.code(), ErrorCode::kResourceExhausted);
    EXPECT_NE(s.message().find("time limit of 1 ms"), std::string_view::npos) << s.to_string();
}

// ---- Templates that must keep working
// ------------------------------------------------------------

std::string rendered(std::string_view source, const ChatRenderOptions& opts = {}) {
    auto t = ChatTemplate::from_source(source);
    if (!t.ok()) {
        return t.status().to_string();
    }
    auto out = t->render(kChat, opts);
    return out.ok() ? *out : out.status().to_string();
}

TEST(ChatTemplateContainerLimits, NormalTemplatesAreNotLimited) {
    // One flat dict with 3,000 entries (a real template has a language table like this).
    EXPECT_EQ(rendered("{% set d = {" + repeat("'a': 'b', ", 3'000) + "} %}{{ d|length }}"), "1");
    EXPECT_EQ(rendered("{{ 1" + repeat("+1", 100) + " }}"), "101");
    EXPECT_EQ(rendered("{% if 0 %}" + repeat("{% elif 0 %}", 100) + "{% else %}x{% endif %}"), "x");
    // A list that grows by one per message.
    EXPECT_EQ(rendered("{% set ns = namespace(l=[], n=0) %}{% for i in range(2000) %}{% set ns.l = "
                       "ns.l + [i] %}{% set ns.n = ns.n + 1 %}{% endfor %}{{ ns.l|length }} "
                       "{{ ns.l[-1] }} {{ ns.n }}"),
              "2000 1999 2000");
    // Values nested as deep as a request may be.
    ChatRenderOptions opts;
    const std::string deep = repeat("[", 60) + repeat("]", 60);
    opts.extra_args_json = R"({"x": )" + deep + "}";
    EXPECT_EQ(rendered("{{ x|tojson }}{{ x }}", opts), deep + deep);
    // Namespaces as macro arguments, and lists in namespaces.
    EXPECT_EQ(rendered("{% macro m(n) %}{% set n.a = [1, 'b'] %}{% endmacro %}{% set ns = "
                       "namespace(a=0) %}{{ m(ns) }}{{ ns.a }}{{ m(n=ns) }}{{ ns.a|tojson }}"),
              "[1, 'b'][1, \"b\"]");
}

TEST(ChatTemplateContainerLimits, GrowingListStaysCheap) {
    // Templates collect messages this way. The 2 s limit leaves room: this takes about 0.1 s.
    for (const char* item : {"[i]", "[{'role': 'user', 'content': 'text', 'n': [i]}]"}) {
        EXPECT_EQ(rendered("{% set ns = namespace(l=[]) %}{% for i in range(4000) %}{% set ns.l = "
                           "ns.l + " +
                           std::string(item) + " %}{% endfor %}{{ ns.l|length }}"),
                  "4000")
            << item;
    }
}

// ---- `is iterable`
// -------------------------------------------------------------------------------

TEST(ChatTemplateIterable, MatchesJinja2) {
    struct Case {
        const char* expr;
        const char* want;
    };

    // Printed by Jinja2 3.1.6.
    const std::vector<Case> cases = {
        {"none", "False"},
        {"missing", "True"},
        {"1", "False"},
        {"1.5", "False"},
        {"true", "False"},
        {"'ab'", "True"},
        {"''", "True"},
        {"[1]", "True"},
        {"[]", "True"},
        {"(1,)", "True"},
        {"{'a': 1}", "True"},
        {"{}", "True"},
        {"range(3)", "True"},
        {"namespace(a=1)", "False"},
        {"[1]|map('string')", "True"},
        {"{'a': 1}.items()", "True"},
        {"messages[0].role", "True"},
        {"messages[0].nope", "True"},
    };
    for (const Case& c : cases) {
        EXPECT_EQ(rendered("{{ (" + std::string(c.expr) + ") is iterable }}"), c.want) << c.expr;
    }
}

TEST(ChatTemplateIterable, NullContentIsNotAListOfParts) {
    // The construct that breaks on many popular templates: an assistant message with tool calls
    // has `content: null`.
    auto t = ChatTemplate::from_source(
        "{% for m in messages %}{% if m.content is string %}{{ m.content }}"
        "{% elif m.content is iterable %}{% for p in m.content %}{{ p.text }}{% endfor %}"
        "{% else %}(none){% endif %};{% endfor %}");
    ASSERT_TRUE(t.ok()) << t.status().to_string();
    auto out = t->render_json(
        R"([{"role": "user", "content": "q"}, {"role": "assistant", "content": null},
            {"role": "user", "content": [{"type": "text", "text": "part"}]}])");
    ASSERT_TRUE(out.ok()) << out.status().to_string();
    EXPECT_EQ(*out, "q;(none);part;");
}

// ---- Size of the source
// ---------------------------------------------------------------------------

TEST(ChatTemplateSourceSize, SourceOver64KiBIsRefused) {
    const std::string fits(std::size_t{64} * 1024, 'x');
    EXPECT_TRUE(ChatTemplate::from_source(fits).ok());
    auto r = ChatTemplate::from_source(fits + "x");
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kParseError);
    EXPECT_NE(r.status().message().find("65536 bytes"), std::string_view::npos)
        << r.status().to_string();
}

TEST(ChatTemplateSourceSize, HugeFilesAreNotRead) {
    const ulie::loader::testing::TempDir temp;
    const std::filesystem::path dir = temp.path();
    // Sparse files, no space on disk.
    constexpr std::uintmax_t kHuge = std::uintmax_t{64} << 20U;  // 64 MiB
    for (const char* name : {"chat_template.jinja", "tokenizer_config.json"}) {
        std::ofstream(dir / name) << "{}";
        std::error_code ec;
        std::filesystem::resize_file(dir / name, kHuge, ec);
        if (ec) {
            GTEST_SKIP() << "no sparse files here: " << ec.message();
        }
        auto r = ChatTemplate::from_model_dir(dir);
        ASSERT_FALSE(r.ok()) << name;
        EXPECT_EQ(r.status().code(), ErrorCode::kParseError) << r.status().to_string();
        EXPECT_NE(r.status().message().find(name), std::string_view::npos)
            << r.status().to_string();
        EXPECT_NE(r.status().message().find("larger than"), std::string_view::npos)
            << r.status().to_string();
        std::filesystem::remove(dir / name);
    }
}

}  // namespace
