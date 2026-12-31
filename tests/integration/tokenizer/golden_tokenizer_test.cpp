// SPDX-License-Identifier: Apache-2.0
// golden_tokenizer_test.cpp: the tokenizer and chat template against the locked Hugging Face
// goldens (D27, tests/golden/<model>/manifest.json) for every model in tools/golden/models.json.
//
// For each corpus prompt: encode equals the manifest's input_ids (text prompts with
// add_special_tokens=True, the chat prompt rendered first and encoded with False); the chat
// template renders exactly the manifest's text; decode of the generated ids equals the manifest's
// generated text; streaming decode joins to the full decode and every piece is whole UTF-8.
//
// The tokenizer files come from the Hugging Face cache at the manifest's pinned revision. When
// they are missing (offline CI), each test is skipped with the download command.

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "tokenizer_test_util.h"
#include "ulie/chat_template.h"
#include "ulie/tokenizer.h"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using ulie::tokenizer::ChatRenderOptions;
using ulie::tokenizer::ChatTemplate;
using ulie::tokenizer::StreamingDecoder;
using ulie::tokenizer::TokenId;
using ulie::tokenizer::Tokenizer;
using ulie::tokenizer::testing::is_valid_utf8;

const fs::path kGoldenDir = ULIE_GOLDEN_DIR;
const fs::path kModelsJson = ULIE_GOLDEN_MODELS_JSON;

// The registry models of T06, the T37 sliding-window variant and the ST6 Mistral pair; the first
// test checks this list against models.json.
const std::vector<std::string> kModels = {"qwen3-0.6b",       "tiny-qwen3",   "tiny-qwen2.5",
                                          "tiny-qwen2.5-swa", "tiny-mistral", "tiny-mistral-swa",
                                          "tiny-llama3.2"};

json read_json(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return json();
    }
    std::stringstream buf;
    buf << in.rdbuf();
    return json::parse(buf.str(), nullptr, /*allow_exceptions=*/false);
}

std::string env_or_empty(const char* name) {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)  // getenv: deprecated by MSVC, fine in single-threaded tests
#endif
    const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe): tests are single-threaded
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return v != nullptr ? std::string(v) : std::string();
}

// Hugging Face hub cache, resolved like huggingface_hub does.
fs::path hf_hub_cache() {
    if (auto v = env_or_empty("HF_HUB_CACHE"); !v.empty()) {
        return v;
    }
    if (auto v = env_or_empty("HF_HOME"); !v.empty()) {
        return fs::path(v) / "hub";
    }
    if (auto v = env_or_empty("XDG_CACHE_HOME"); !v.empty()) {
        return fs::path(v) / "huggingface" / "hub";
    }
    auto home = env_or_empty("HOME");
    if (home.empty()) {
        home = env_or_empty("USERPROFILE");
    }
    return fs::path(home) / ".cache" / "huggingface" / "hub";
}

std::vector<TokenId> ids_of(const json& array) {
    return array.get<std::vector<TokenId>>();
}

std::string extra_args_of(const json& template_kwargs) {
    json extra = template_kwargs;
    extra.erase("add_generation_prompt");
    return extra.dump();
}

class GoldenTokenizer : public ::testing::TestWithParam<std::string> {
protected:
    void SetUp() override {
        const fs::path manifest_path = kGoldenDir / GetParam() / "manifest.json";
        manifest_ = read_json(manifest_path);
        ASSERT_TRUE(manifest_.is_object())
            << "missing or unreadable golden manifest " << manifest_path
            << " (make goldens writes it; Santhosh locks it, D27)";
        std::string repo = manifest_.at("repo").get<std::string>();
        const std::string revision = manifest_.at("revision").get<std::string>();
        std::string folder = "models--" + repo;
        for (std::size_t pos = 0; (pos = folder.find('/', pos)) != std::string::npos;) {
            folder.replace(pos, 1, "--");
        }
        snapshot_ = hf_hub_cache() / folder / "snapshots" / revision;
        if (!fs::exists(snapshot_ / "tokenizer.json")) {
            GTEST_SKIP() << "tokenizer files of " << repo << "@" << revision << " are not in "
                         << snapshot_ << ". Download them with:\n  uvx --from huggingface_hub hf "
                         << "download " << repo << " --revision " << revision
                         << " --include 'tokenizer*' 'chat_template.jinja'";
        }
        auto tok = Tokenizer::open(snapshot_ / "tokenizer.json");
        ASSERT_TRUE(tok.ok()) << tok.status().to_string();
        tokenizer_ = std::make_unique<Tokenizer>(std::move(tok).value());
    }

    // Streams `ids`, checks every piece is whole UTF-8, returns the joined text; `held` counts
    // pushes that returned nothing.
    std::string stream(const std::vector<TokenId>& ids, int* held) const {
        StreamingDecoder dec(*tokenizer_, false);
        std::string joined;
        for (const TokenId id : ids) {
            auto piece = dec.push(id);
            EXPECT_TRUE(piece.ok()) << piece.status().to_string();
            if (!piece.ok()) {
                return joined;
            }
            EXPECT_TRUE(is_valid_utf8(*piece)) << "invalid UTF-8 piece after id " << id;
            *held += piece->empty() ? 1 : 0;
            joined += *piece;
        }
        auto tail = dec.finish();
        EXPECT_TRUE(tail.ok() && is_valid_utf8(*tail));
        return joined + tail.value_or(std::string());
    }

    json manifest_;
    fs::path snapshot_;
    std::unique_ptr<Tokenizer> tokenizer_;
};

TEST(GoldenTokenizerRegistry, ModelListMatchesModelsJson) {
    const json models = read_json(kModelsJson);
    ASSERT_TRUE(models.is_object()) << kModelsJson;
    std::vector<std::string> slugs;
    for (const auto& m : models.at("models")) {
        slugs.push_back(m.at("slug").get<std::string>());
    }
    EXPECT_EQ(slugs, kModels) << "update kModels in this test when the registry changes";
}

TEST_P(GoldenTokenizer, EncodeMatchesHuggingFace) {
    int checked = 0;
    for (const auto& p : manifest_.at("prompts")) {
        SCOPED_TRACE("prompt " + p.at("id").get<std::string>());
        const bool add_special = p.at("add_special_tokens").get<bool>();
        const std::string text = p.at("kind") == "chat"
                                     ? p.at("chat_template_text").get<std::string>()
                                     : p.at("text").get<std::string>();
        auto ids = tokenizer_->encode(text, add_special);
        ASSERT_TRUE(ids.ok()) << ids.status().to_string();
        EXPECT_EQ(*ids, ids_of(p.at("input_ids")));
        const std::size_t bound = tokenizer_->min_tokens(text);
        EXPECT_GT(bound, 0U);
        EXPECT_LE(bound, ids->size());
        ++checked;
    }
    EXPECT_EQ(checked, 8);
}

TEST_P(GoldenTokenizer, DecodeMatchesHuggingFace) {
    for (const auto& p : manifest_.at("prompts")) {
        SCOPED_TRACE("prompt " + p.at("id").get<std::string>());
        auto text = tokenizer_->decode(ids_of(p.at("generated_ids")), false);
        ASSERT_TRUE(text.ok()) << text.status().to_string();
        EXPECT_EQ(*text, p.at("generated_text").get<std::string>());
        if (p.at("kind") == "text") {
            // Round trip: the prompt ids decode back to the prompt (BOS skipped as special).
            EXPECT_EQ(tokenizer_->decode(ids_of(p.at("input_ids")), true).value_or("<error>"),
                      p.at("text").get<std::string>());
        }
    }
}

TEST_P(GoldenTokenizer, ChatTemplateMatchesHuggingFace) {
    auto tmpl = ChatTemplate::from_model_dir(snapshot_);
    ASSERT_TRUE(tmpl.ok()) << tmpl.status().to_string();
    int checked = 0;
    for (const auto& p : manifest_.at("prompts")) {
        if (p.at("kind") != "chat") {
            continue;
        }
        SCOPED_TRACE("prompt " + p.at("id").get<std::string>());
        ChatRenderOptions opts;
        const json& kwargs = p.at("template_kwargs");
        opts.add_generation_prompt = kwargs.value("add_generation_prompt", false);
        opts.extra_args_json = extra_args_of(kwargs);
        auto out = tmpl->render_json(p.at("messages").dump(), opts);
        ASSERT_TRUE(out.ok()) << out.status().to_string();
        EXPECT_EQ(*out, p.at("chat_template_text").get<std::string>());
        ++checked;
    }
    EXPECT_EQ(checked, 1);
}

TEST_P(GoldenTokenizer, StreamingDecodeKeepsUtf8Whole) {
    for (const auto& p : manifest_.at("prompts")) {
        const std::string id = p.at("id").get<std::string>();
        SCOPED_TRACE("prompt " + id);
        for (const char* field : {"input_ids", "generated_ids"}) {
            SCOPED_TRACE(field);
            const auto ids = ids_of(p.at(field));
            int held = 0;
            const std::string joined = stream(ids, &held);
            EXPECT_EQ(joined, tokenizer_->decode(ids, false).value_or("<error>"));
            if ((id == "tamil" || id == "emoji") && std::string(field) == "input_ids") {
                EXPECT_GT(held, 0) << "split characters must be held back";
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Models, GoldenTokenizer, ::testing::ValuesIn(kModels),
                         [](const ::testing::TestParamInfo<std::string>& param_info) {
                             std::string name = param_info.param;
                             for (char& c : name) {
                                 if (c == '-' || c == '.') {
                                     c = '_';
                                 }
                             }
                             return name;
                         });

}  // namespace
