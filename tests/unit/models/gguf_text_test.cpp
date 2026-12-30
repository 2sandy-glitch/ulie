// SPDX-License-Identifier: Apache-2.0
// gguf_text_test.cpp: a GGUF file and the tokenizer.json it is used with must have the same tokens,
// and the ids that stop a text come from generation_config.json, else from the file (RFC-0009).

#include "models/gguf_text.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "gguf_test_util.h"
#include "loader_test_util.h"
#include "models/gguf_model.h"
#include "tiny_gguf_util.h"
#include "ulie/gguf.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace {

using ulie::ErrorCode;
using ulie::Status;
using ulie::loader::GgufFile;
using ulie::loader::testing::GgufBuilder;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::write_file;
using ulie::loader::testing::write_text;
using ulie::models::check_token_list;
using ulie::models::gguf_model_config;
using ulie::models::ModelConfig;
using ulie::models::read_stop_ids;
using ulie::models::cpu::testing::TinyGguf;

// ---- check_token_list ---------------------------------------------------------------------------

constexpr std::string_view kTokens = "tokenizer.ggml.tokens";
constexpr std::string_view kTypes = "tokenizer.ggml.token_type";

// A tokenizer.json with the ids 0-3, and a file that pads them to 6.
const std::map<int32_t, std::string> kTokenizer = {{0, "a"}, {1, "b"}, {2, "\n"}, {3, "<|end|>"}};
const std::vector<std::string> kList = {"a", "b", "\n", "<|end|>", "[PAD4]", "[PAD5]"};
const std::vector<int32_t> kListTypes = {1, 1, 1, 3, 5, 5};

std::optional<std::string> text_of(int32_t id) {
    const auto it = kTokenizer.find(id);
    return it != kTokenizer.end() ? std::optional(it->second) : std::nullopt;
}

// The answer for a file with the metadata `fill` writes, for a model with `vocab_size` rows.
Status check(const std::function<void(GgufBuilder&)>& fill, int64_t vocab_size = 6,
             int32_t tokenizer_size = 4) {
    const TempDir dir;
    GgufBuilder b;
    fill(b);
    write_file(dir / "t.gguf", b.build());
    const auto file = GgufFile::open(dir / "t.gguf");
    EXPECT_TRUE(file.ok()) << file.status().to_string();
    return file.ok() ? check_token_list(**file, vocab_size, tokenizer_size, text_of)
                     : file.status();
}

Status check_lists(const std::vector<std::string>& tokens, const std::vector<int32_t>& types) {
    return check([&](GgufBuilder& b) {
        b.kv_strings(kTokens, tokens);
        b.kv_i32s(kTypes, types);
    });
}

void expect_refused(const Status& s, const std::vector<std::string>& parts) {
    EXPECT_EQ(s.code(), ErrorCode::kInvalidArgument) << s.to_string();
    for (const std::string& part : parts) {
        EXPECT_NE(s.message().find(part), std::string_view::npos) << part << ": " << s.message();
    }
}

TEST(GgufTokenList, EqualTokensWithUnusedPaddingAreAccepted) {
    const Status s = check_lists(kList, kListTypes);
    EXPECT_TRUE(s.ok()) << s.to_string();
}

TEST(GgufTokenList, TheFirstIdThatDiffersIsNamedWithBothTexts) {
    auto tokens = kList;
    tokens[1] = "x";
    tokens[3] = "y";
    expect_refused(check_lists(tokens, kListTypes), {"id 1", "\"x\"", "\"b\"", "--tokenizer"});
}

TEST(GgufTokenList, TextFromTheFileIsEscapedAndCut) {
    auto tokens = kList;
    tokens[2] = "\x1b[2J" + std::string(500, 'z');
    const Status s = check_lists(tokens, kListTypes);
    expect_refused(s, {"id 2", "\\x1b[2J", "\"\\x0a\""});
    EXPECT_EQ(s.message().find('\x1b'), std::string_view::npos);
    EXPECT_LT(s.message().size(), 500U);
}

TEST(GgufTokenList, AFurtherIdMustBeMarkedUnused) {
    auto types = kListTypes;
    types[5] = 1;
    expect_refused(check_lists(kList, types), {"id 5", "[PAD5]", "unused"});
    // Without the type list nothing says that the further ids are unused.
    expect_refused(check([](GgufBuilder& b) { b.kv_strings(kTokens, kList); }),
                   {"id 4", std::string(kTypes)});
}

TEST(GgufTokenList, NoTypeListIsNeededWithoutFurtherIds) {
    const Status s = check(
        [](GgufBuilder& b) { b.kv_strings(kTokens, {"a", "b", "\n", "<|end|>"}); }, /*vocab=*/4);
    EXPECT_TRUE(s.ok()) << s.to_string();
}

TEST(GgufTokenList, ATokenizerWithMoreIdsThanTheFileIsRefused) {
    expect_refused(check([](GgufBuilder& b) { b.kv_strings(kTokens, {"a", "b", "\n"}); },
                         /*vocab=*/3),
                   {"id 3", "<|end|>"});
    // tokenizer.json may skip ids, so its last id can be past its number of ids.
    expect_refused(check([](GgufBuilder& b) { b.kv_strings(kTokens, {"a", "b", "\n", "<|end|>"}); },
                         /*vocab=*/4, /*tokenizer_size=*/5),
                   {"tokenizer.json has 5 tokens", "4"});
}

TEST(GgufTokenList, TheListsMustFitEachOther) {
    auto types = kListTypes;
    types.pop_back();
    expect_refused(check_lists(kList, types), {std::string(kTypes), "5", "6"});
    expect_refused(check([](GgufBuilder& b) { b.kv_strings(kTokens, kList); }, /*vocab=*/7),
                   {std::string(kTokens), "6", "7"});
}

TEST(GgufTokenList, AMissingOrMistypedListIsNamed) {
    expect_refused(check([](GgufBuilder& b) { b.kv_u32("general.x", 1); }), {std::string(kTokens)});
    expect_refused(check([](GgufBuilder& b) { b.kv_i32s(kTokens, {1, 2, 3, 4, 5, 6}); }),
                   {std::string(kTokens)});
    expect_refused(check([](GgufBuilder& b) {
                       b.kv_strings(kTokens, kList);
                       b.kv_strings(kTypes, kList);
                   }),
                   {std::string(kTypes)});
}

// ---- read_stop_ids ------------------------------------------------------------------------------

class GgufStopIds : public ::testing::Test {
protected:
    // Opens `tiny` and takes its stop ids from the folder text/.
    ulie::Result<ulie::models::StopIds> read() {
        tiny.write_gguf(dir / "m.gguf");
        ULIE_ASSIGN_OR_RETURN(const std::unique_ptr<GgufFile> file, GgufFile::open(dir / "m.gguf"));
        ULIE_ASSIGN_OR_RETURN(config, gguf_model_config(*file));
        return read_stop_ids(*file, dir / "text", config);
    }

    [[nodiscard]] std::vector<int64_t> ids() const {
        const auto s = config.stop_token_ids();
        return {s.begin(), s.end()};
    }

    TempDir dir;
    TinyGguf tiny;
    ModelConfig config;
};

TEST_F(GgufStopIds, ComeFromGenerationConfigAsForSafetensors) {
    tiny.stop_ids = {257, 10};
    tiny.write_text_files(dir / "text");
    const auto got = read();
    ASSERT_TRUE(got.ok()) << got.status().to_string();
    EXPECT_EQ(ids(), (std::vector<int64_t>{257, 10}));
    EXPECT_EQ(got->source, "generation_config.json");
    EXPECT_FALSE(got->missing_eos.has_value());
}

TEST_F(GgufStopIds, AreTheFilesOwnWithoutGenerationConfig) {
    tiny.stop_ids = {};
    tiny.write_text_files(dir / "text");
    tiny.more = [](GgufBuilder& b) {
        b.kv_u32("tokenizer.ggml.eot_token_id", 257);  // the same as eos: listed once
        b.kv_u32("tokenizer.ggml.eom_token_id", 11);
    };
    const auto got = read();
    ASSERT_TRUE(got.ok()) << got.status().to_string();
    EXPECT_EQ(ids(), (std::vector<int64_t>{257, 11}));
    EXPECT_EQ(got->source, "gguf");
    EXPECT_FALSE(got->missing_eos.has_value());
}

TEST_F(GgufStopIds, AreTheFilesOwnWhenGenerationConfigHasNoEos) {
    tiny.write_text_files(dir / "text");
    write_text(dir / "text/generation_config.json", R"({"temperature": 0.6})");
    const auto got = read();
    ASSERT_TRUE(got.ok()) << got.status().to_string();
    EXPECT_EQ(ids(), std::vector<int64_t>{257});
    EXPECT_EQ(got->source, "gguf");
}

TEST_F(GgufStopIds, TheFilesEosIsReportedWhenTheListLacksIt) {
    tiny.stop_ids = {10};
    tiny.write_text_files(dir / "text");
    const auto got = read();
    ASSERT_TRUE(got.ok()) << got.status().to_string();
    EXPECT_EQ(ids(), std::vector<int64_t>{10});
    ASSERT_TRUE(got->missing_eos.has_value());
    EXPECT_EQ(*got->missing_eos, 257);
}

TEST_F(GgufStopIds, ThereMayBeNone) {
    tiny.eos.reset();
    tiny.stop_ids = {};
    tiny.write_text_files(dir / "text");
    const auto got = read();
    ASSERT_TRUE(got.ok()) << got.status().to_string();
    EXPECT_TRUE(ids().empty());
    EXPECT_EQ(got->source, "none");
}

TEST_F(GgufStopIds, OutsideTheVocabularyAreRefused) {
    tiny.write_text_files(dir / "text");
    write_text(dir / "text/generation_config.json", R"({"eos_token_id": [257, 288]})");
    auto got = read();
    ASSERT_FALSE(got.ok());
    expect_refused(got.status(), {"stop id 288", "288 tokens"});

    // 2^32 - 1 is how some files write "none"; as an int32 it would be -1.
    tiny.eos = 0xFFFFFFFFU;
    write_text(dir / "text/generation_config.json", "{}");
    got = read();
    ASSERT_FALSE(got.ok());
    expect_refused(got.status(), {"stop id 4294967295"});
}

TEST_F(GgufStopIds, ABrokenGenerationConfigIsNamed) {
    tiny.write_text_files(dir / "text");
    write_text(dir / "text/generation_config.json", "{");
    const auto got = read();
    ASSERT_FALSE(got.ok());
    EXPECT_EQ(got.status().code(), ErrorCode::kParseError);
    EXPECT_NE(got.status().message().find("generation_config.json"), std::string_view::npos);
}

}  // namespace
