// SPDX-License-Identifier: Apache-2.0
// generation_config_test.cpp: generation_config.json is recorded, and load_model_config reads both.

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "loader_test_util.h"
#include "models_test_util.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace {

using nlohmann::json;
using ulie::ErrorCode;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::write_text;
using ulie::models::load_model_config;
using ulie::models::parse_generation_config;
using ulie::models::testing::read_sample;

TEST(GenerationConfig, Qwen3SampleIsRecorded) {
    const auto g = parse_generation_config(read_sample("qwen3-0.6b.generation_config.json"));
    ASSERT_TRUE(g.ok()) << g.status().to_string();
    EXPECT_TRUE(g->present);
    EXPECT_EQ(g->bos_token_id, 151643);
    EXPECT_EQ(g->eos_token_ids, (std::vector<int64_t>{151645, 151643}));
    EXPECT_EQ(g->pad_token_id, 151643);
    EXPECT_EQ(g->do_sample, true);
    EXPECT_DOUBLE_EQ(g->temperature.value_or(-1.0), 0.6);
    EXPECT_EQ(g->top_k, 20);
    EXPECT_DOUBLE_EQ(g->top_p.value_or(-1.0), 0.95);
    EXPECT_FALSE(g->repetition_penalty.has_value());
}

TEST(GenerationConfig, RepetitionPenaltyIsRecordedOnly) {
    const auto g = parse_generation_config(read_sample("tiny-qwen2.5.generation_config.json"));
    ASSERT_TRUE(g.ok()) << g.status().to_string();
    EXPECT_DOUBLE_EQ(g->repetition_penalty.value_or(-1.0), 1.05);
}

TEST(GenerationConfig, WrongTypesNameTheField) {
    for (const char* key : {"eos_token_id", "temperature", "top_k", "do_sample"}) {
        SCOPED_TRACE(key);
        json j = json::parse(read_sample("qwen3-0.6b.generation_config.json"));
        j[key] = "bad";
        const auto g = parse_generation_config(j.dump());
        ASSERT_FALSE(g.ok());
        EXPECT_EQ(g.status().code(), ErrorCode::kParseError);
        EXPECT_NE(g.status().message().find(key), std::string_view::npos) << g.status().to_string();
    }
    EXPECT_EQ(parse_generation_config("{").status().code(), ErrorCode::kParseError);
    EXPECT_EQ(parse_generation_config("[]").status().code(), ErrorCode::kParseError);
}

TEST(GenerationConfig, UnknownKeysAreIgnored) {
    const auto g = parse_generation_config(R"({"eos_token_id": 2, "cache_implementation": "x"})");
    ASSERT_TRUE(g.ok()) << g.status().to_string();
    EXPECT_EQ(g->eos_token_ids, std::vector<int64_t>{2});
}

TEST(LoadModelConfig, ReadsBothFilesAndPrefersGenerationEos) {
    const TempDir dir;
    write_text(dir / "config.json", read_sample("qwen3-0.6b.config.json"));
    write_text(dir / "generation_config.json", read_sample("qwen3-0.6b.generation_config.json"));
    const auto c = load_model_config(dir.path());
    ASSERT_TRUE(c.ok()) << c.status().to_string();
    EXPECT_EQ(c->eos_token_ids, std::vector<int64_t>{151645});
    EXPECT_TRUE(c->generation.present);
    const auto stops = c->stop_token_ids();
    EXPECT_EQ(std::vector<int64_t>(stops.begin(), stops.end()),
              (std::vector<int64_t>{151645, 151643}));
}

TEST(LoadModelConfig, GenerationConfigIsOptional) {
    const TempDir dir;
    write_text(dir / "config.json", read_sample("qwen3-0.6b.config.json"));
    const auto c = load_model_config(dir.path());
    ASSERT_TRUE(c.ok()) << c.status().to_string();
    EXPECT_FALSE(c->generation.present);
    const auto stops = c->stop_token_ids();
    EXPECT_EQ(std::vector<int64_t>(stops.begin(), stops.end()), std::vector<int64_t>{151645});
}

TEST(LoadModelConfig, MissingConfigIsNotFound) {
    const TempDir dir;
    const auto c = load_model_config(dir.path());
    ASSERT_FALSE(c.ok());
    EXPECT_EQ(c.status().code(), ErrorCode::kNotFound);
    EXPECT_NE(c.status().message().find("config.json"), std::string_view::npos);
}

TEST(LoadModelConfig, ErrorsNameTheFile) {
    const TempDir dir;
    write_text(dir / "config.json", read_sample("qwen3-0.6b.config.json"));
    write_text(dir / "generation_config.json", R"({"top_k": "x"})");
    const auto c = load_model_config(dir.path());
    ASSERT_FALSE(c.ok());
    EXPECT_EQ(c.status().code(), ErrorCode::kParseError);
    EXPECT_NE(c.status().message().find("generation_config.json"), std::string_view::npos)
        << c.status().to_string();
    EXPECT_NE(c.status().message().find("top_k"), std::string_view::npos);
}

// The engine compares stop ids with sampled ids as 32-bit numbers: 2^32 + 2 would stop at token 2.
TEST(LoadModelConfig, StopIdsOutsideTheVocabularyAreRefused) {
    json config = json::parse(read_sample("qwen3-0.6b.config.json"));
    const int64_t vocab = config["vocab_size"].get<int64_t>();
    for (const int64_t bad : {int64_t{-1}, vocab, (int64_t{1} << 32) + 2}) {
        SCOPED_TRACE(bad);
        config["eos_token_id"] = bad;
        const TempDir dir;
        write_text(dir / "config.json", config.dump());
        const auto only_config = load_model_config(dir.path());
        ASSERT_FALSE(only_config.ok());
        EXPECT_EQ(only_config.status().code(), ErrorCode::kOutOfRange);
        EXPECT_EQ(only_config.status().message(),
                  (dir / "config.json").string() + ": eos_token_id " + std::to_string(bad) +
                      " is outside the vocabulary (0 to " + std::to_string(vocab - 1) + ")");

        // The ids of generation_config.json are the ones in use when it has any.
        write_text(dir / "generation_config.json", R"({"eos_token_id": [2, 3]})");
        EXPECT_TRUE(load_model_config(dir.path()).ok());
        write_text(dir / "generation_config.json", json{{"eos_token_id", {2, bad}}}.dump());
        const auto both = load_model_config(dir.path());
        ASSERT_FALSE(both.ok());
        EXPECT_NE(both.status().message().find("generation_config.json: eos_token_id"),
                  std::string_view::npos)
            << both.status().to_string();
    }
    config["eos_token_id"] = {0, vocab - 1};
    const TempDir dir;
    write_text(dir / "config.json", config.dump());
    EXPECT_TRUE(load_model_config(dir.path()).ok());
}

TEST(LoadModelConfig, OversizedConfigIsRefusedBeforeReading) {
    const TempDir dir;
    write_text(dir / "config.json", std::string(2U << 20U, ' '));
    const auto c = load_model_config(dir.path());
    ASSERT_FALSE(c.ok());
    EXPECT_EQ(c.status().code(), ErrorCode::kParseError);
    EXPECT_NE(c.status().message().find("limit"), std::string_view::npos) << c.status().to_string();
}

}  // namespace
