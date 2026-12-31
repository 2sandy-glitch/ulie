// SPDX-License-Identifier: Apache-2.0
// min_tokens_test.cpp: Tokenizer::min_tokens is never above the real number of tokens, whatever
// the tokenizer does to the text, and says 0 for tokenizers where no text is too long.

#include <cstddef>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "tokenizer_test_util.h"
#include "ulie/tokenizer.h"

namespace {

using nlohmann::json;
using ulie::tokenizer::Tokenizer;
using ulie::tokenizer::testing::byte_level_tokenizer_json;

Tokenizer load(const json& j) {
    auto tok = Tokenizer::from_json(j.dump());
    EXPECT_TRUE(tok.ok()) << tok.status().to_string();
    return std::move(tok).value();
}

json byte_level() {
    return json::parse(byte_level_tokenizer_json());
}

json added(int id, const char* content, bool strip, bool normalized) {
    return {{"id", id},        {"content", content}, {"single_word", false},
            {"lstrip", strip}, {"rstrip", strip},    {"normalized", normalized},
            {"special", false}};
}

// The Llama 2 and Mistral kind: "\u2581" (E2 96 81) for a space, "<0xHH>" for unknown characters.
json byte_fallback() {
    json vocab = {{"<unk>", 0}};
    constexpr std::string_view kHex = "0123456789ABCDEF";
    for (unsigned b = 0; b < 256; ++b) {
        vocab[std::string("<0x") + kHex[b / 16] + kHex[b % 16] + ">"] = b + 1;
    }
    for (const char* entry : {"a", "b", "e", "h", "he", "\u2581", "\u2581\u2581", "\u2581he"}) {
        const std::size_t id = vocab.size();
        vocab[entry] = id;
    }
    json j = byte_level();
    j["added_tokens"] = json::array({added(300, "<s>", false, false)});
    j["pre_tokenizer"] = nullptr;
    j["decoder"] = nullptr;
    j["normalizer"] = {
        {"type", "Sequence"},
        {"normalizers",
         {{{"type", "Prepend"}, {"prepend", "\u2581"}},
          {{"type", "Replace"}, {"pattern", {{"String", " "}}}, {"content", "\u2581"}}}}};
    j["model"]["vocab"] = vocab;
    j["model"]["merges"] = {"h e", "\u2581 \u2581", "\u2581 he"};
    j["model"]["unk_token"] = "<unk>";
    j["model"]["byte_fallback"] = true;
    j["model"]["fuse_unk"] = true;
    return j;
}

json metaspace(json j) {
    j["normalizer"] = nullptr;
    j["pre_tokenizer"] = {{"type", "Metaspace"},
                          {"replacement", "\u2581"},
                          {"prepend_scheme", "first"},
                          {"split", false}};
    return j;
}

struct Named {
    const char* name;
    json tokenizer;
};

std::vector<Named> with_a_bound() {
    json nfc = byte_level();
    nfc["normalizer"] = {{"type", "NFC"}};
    json strips = byte_level();
    strips["added_tokens"].push_back(added(258, "<x>", true, false));
    strips["added_tokens"].push_back(added(259, "ahe", true, true));
    json prefix_space = byte_level();
    prefix_space["pre_tokenizer"]["add_prefix_space"] = true;
    json shorter = byte_level();  // three bytes become one
    shorter["normalizer"] = {
        {"type", "Replace"}, {"pattern", {{"String", "aaa"}}}, {"content", "b"}};
    json dropped = byte_level();  // BPE drops the byte 'b', which has no entry
    dropped["model"]["vocab"].erase("b");
    json split = byte_level();
    split["pre_tokenizer"] = {{"type", "Sequence"},
                              {"pretokenizers",
                               {{{"type", "Split"},
                                 {"pattern", {{"String", "h"}}},
                                 {"behavior", "MergedWithPrevious"},
                                 {"invert", false}},
                                byte_level()["pre_tokenizer"]}}};
    return {{"byte level", byte_level()},
            {"NFC", nfc},
            {"added tokens that eat spaces", strips},
            {"prefix space", prefix_space},
            {"replacing normalizer", shorter},
            {"dropped byte", dropped},
            {"split first", split},
            {"byte fallback", byte_fallback()},
            {"metaspace", metaspace(byte_fallback())}};
}

TEST(MinTokens, IsNeverAboveTheRealCount) {
    const std::vector<std::string> pieces = {
        "a",       "b",      "h",         "e",       "he",     " ",
        "   ",     "7",      "\n",        "<",       "<x>",    "<s>",
        "<|end|>", "ahe",    "aaa",       "e\u0301", "\u00e9", "\u0ba4\u0bae\u0bbf",
        "\u5317",  "\u2581", "\U0001F44D"};
    for (const Named& c : with_a_bound()) {
        SCOPED_TRACE(c.name);
        const Tokenizer tok = load(c.tokenizer);
        std::mt19937 rng(7);
        std::size_t with_bound = 0;
        for (int round = 0; round < 3000; ++round) {
            std::string text;
            for (auto n = rng() % 30; n > 0; --n) {
                text += pieces[rng() % pieces.size()];
            }
            auto ids = tok.encode(text, /*add_special=*/false);
            ASSERT_TRUE(ids.ok()) << ids.status().to_string();
            const std::size_t bound = tok.min_tokens(text);
            ASSERT_LE(bound, ids->size()) << text;
            with_bound += bound > 0 ? 1 : 0;
        }
        EXPECT_GT(with_bound, 2000U);  // the check above was not empty
    }
}

TEST(MinTokens, IsExactWhereEveryByteIsAToken) {
    const Tokenizer tok = load(byte_level());
    EXPECT_EQ(tok.min_tokens(std::string(1000, '7')), 1000U);
    EXPECT_EQ(tok.min_tokens(""), 0U);
    EXPECT_EQ(tok.min_tokens("hehe"), 2U);
    EXPECT_EQ(tok.min_tokens("<|end|><|end|>"), 2U);
    EXPECT_EQ(tok.min_tokens("\xff"), 0U);  // not UTF-8: encode() reports it
}

// With each of these, a text of any length can fit in a few tokens, so there must be no bound.
TEST(MinTokens, IsZeroWhereNoTextIsTooLong) {
    json truncates = byte_level();
    truncates["truncation"] = {
        {"direction", "Right"}, {"max_length", 5}, {"strategy", "LongestFirst"}, {"stride", 0}};
    json removes = byte_level();
    removes["pre_tokenizer"] = {{"type", "Sequence"},
                                {"pretokenizers",
                                 {{{"type", "Split"},
                                   {"pattern", {{"String", "7"}}},
                                   {"behavior", "Removed"},
                                   {"invert", false}},
                                  byte_level()["pre_tokenizer"]}}};
    json one_unknown = byte_level();
    one_unknown["pre_tokenizer"] = nullptr;
    one_unknown["model"]["vocab"] = {{"<unk>", 0}};
    one_unknown["model"]["merges"] = json::array();
    one_unknown["model"]["unk_token"] = "<unk>";
    one_unknown["model"]["fuse_unk"] = true;
    json word_level = byte_level();
    word_level["pre_tokenizer"] = nullptr;
    word_level["model"] = {
        {"type", "WordLevel"}, {"vocab", {{"<unk>", 0}}}, {"unk_token", "<unk>"}};
    json word_piece = byte_level();
    word_piece["pre_tokenizer"] = nullptr;
    word_piece["model"] = {{"type", "WordPiece"},
                           {"vocab", {{"<unk>", 0}}},
                           {"unk_token", "<unk>"},
                           {"continuing_subword_prefix", "##"},
                           {"max_input_chars_per_word", 100}};
    json unigram = byte_level();
    unigram["pre_tokenizer"] = nullptr;
    unigram["model"] = {
        {"type", "Unigram"},
        {"unk_id", 0},
        {"vocab", json::array({json::array({"<unk>", 0.0}), json::array({"a", -1.0})})},
        {"byte_fallback", false}};
    const std::string text(5000, '7');
    for (const Named& c : std::vector<Named>{{"truncation", truncates},
                                             {"removing split", removes},
                                             {"fused unknown", one_unknown},
                                             {"WordLevel", word_level},
                                             {"WordPiece", word_piece},
                                             {"Unigram", unigram}}) {
        SCOPED_TRACE(c.name);
        const Tokenizer tok = load(c.tokenizer);
        auto ids = tok.encode(text, /*add_special=*/false);
        ASSERT_TRUE(ids.ok()) << ids.status().to_string();
        EXPECT_LE(ids->size(), 5U);
        EXPECT_EQ(tok.min_tokens(text), 0U);
    }
}

}  // namespace
