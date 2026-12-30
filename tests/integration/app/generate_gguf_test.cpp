// SPDX-License-Identifier: Apache-2.0
// generate_gguf_test.cpp: `ulie generate` on a GGUF file (RFC-0009): the text of the safetensors
// twin, its stop rules, and an exit code with a reason for every file it cannot run.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <ostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "commands.h"
#include "engine/generate/sample_generate.h"
#include "gguf_command_util.h"
#include "gguf_test_util.h"
#include "loader_test_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "sampler/sampling_params.h"
#include "sampler/stop_checker.h"
#include "ulie/tokenizer.h"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using ulie::app::testing::join;
using ulie::app::testing::run;
using ulie::app::testing::RunResult;
using ulie::loader::testing::GgufBuilder;
using Strings = std::vector<std::string>;

constexpr const char* kPrompt = "the cat sat";

// What generate printed: the text, and the summary without the fields that are times.
struct Answer {
    std::string text;
    json summary = json::object();

    bool operator==(const Answer&) const = default;

    friend void PrintTo(const Answer& a, std::ostream* os) { *os << a.text << '\n' << a.summary; }
};

Answer answer(const RunResult& r) {
    EXPECT_EQ(r.code, ulie::app::kExitOk) << r.err;
    const std::string lines = r.out.substr(0, r.out.find_last_not_of('\n') + 1);
    const auto last = lines.rfind('\n');
    if (r.code != ulie::app::kExitOk || last == std::string::npos) {
        return {};
    }
    Answer a{.text = lines.substr(0, last), .summary = json::parse(lines.substr(last + 1))};
    for (const char* key :
         {"prefill_ms", "prefill_tokens_per_s", "decode_ms", "decode_tokens_per_s"}) {
        a.summary.erase(key);
    }
    return a;
}

class GenerateGguf : public ulie::app::testing::GgufCommandTest {
protected:
    [[nodiscard]] static RunResult generate(const Strings& model, const Strings& more) {
        // Without a seed the summary shows a random one.
        return run(
            join(join({"generate"}, model),
                 join({"--prompt", kPrompt, "--max-new-tokens", "24", "--seed", "7"}, more)));
    }

    [[nodiscard]] Answer gguf(const Strings& more = {}) const {
        return answer(generate(gguf_flags(), more));
    }

    [[nodiscard]] Answer twin(const Strings& more = {}) const {
        return answer(generate(twin_flags(), more));
    }

    // The greedy tokens of the twin, with no stop rule.
    [[nodiscard]] std::vector<int32_t> greedy_ids() const {
        auto model = ulie::models::cpu::LlamaCpuModel::load(dir / "twin", nullptr);
        auto tok = ulie::tokenizer::Tokenizer::open(dir / "twin" / "tokenizer.json");
        EXPECT_TRUE(model.ok() && tok.ok());
        const auto prompt = tok->encode(kPrompt, /*add_special=*/true);
        ulie::sampler::SamplingParams params;
        params.temperature = 0.0F;
        params.max_tokens = 24;
        ulie::sampler::StopChecker stop(params, std::span<const int32_t>{});
        const auto result = ulie::engine::sample_generate(*model, *prompt, params, 0, stop);
        EXPECT_TRUE(result.ok()) << result.status().to_string();
        return result.ok() ? result->tokens : std::vector<int32_t>{};
    }

    // The place in `ids` of the first token that differs from all before it, not counting place 0.
    [[nodiscard]] static std::size_t new_token(const std::vector<int32_t>& ids) {
        for (std::size_t i = 1; i < ids.size(); ++i) {
            if (std::find(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(i), ids[i]) ==
                ids.begin() + static_cast<std::ptrdiff_t>(i)) {
                return i;
            }
        }
        return 0;
    }
};

TEST_F(GenerateGguf, GivesTheTextOfItsTwin) {
    write_files();
    const std::vector<Strings> cases = {
        {"--ignore-eos"},
        {"--ignore-eos", "--chat"},
        {"--ignore-eos", "--temperature", "1"},
        {"--ignore-eos", "--kv-cache", "contiguous"},
        {"--ignore-eos", "--device", "cpu"},
    };
    for (const Strings& c : cases) {
        SCOPED_TRACE(json(c).dump());
        const Answer a = gguf(c);
        EXPECT_EQ(a, twin(c));
        EXPECT_FALSE(a.text.empty());
        EXPECT_EQ(a.summary.value("generated_tokens", 0), 24);
    }
}

// The oracle sees a difference: one other weight gives another text.
TEST_F(GenerateGguf, AChangedWeightChangesTheText) {
    tiny.changed_weight = true;
    write_files();
    EXPECT_NE(gguf({"--ignore-eos"}).text, twin({"--ignore-eos"}).text);
}

// The stop ids are those of the folder's generation_config.json, as for the twin.
TEST_F(GenerateGguf, StopsAtTheIdsOfTheFolder) {
    write_files();
    const std::vector<int32_t> ids = greedy_ids();
    const std::size_t at = new_token(ids);
    ASSERT_GT(at, 0U) << "every greedy token is the same: choose another prompt";
    tiny.stop_ids = {ids[at]};
    write_files();
    const Answer a = gguf();
    EXPECT_EQ(a.summary.value("generated_tokens", 0U), at + 1);
    EXPECT_EQ(a.summary.value("finish_reason", ""), "stop");
    EXPECT_EQ(a, twin());
}

// Without that file, the end-of-text id of the GGUF stops the text.
TEST_F(GenerateGguf, StopsAtTheIdOfTheFileWhenTheFolderNamesNone) {
    write_files();
    const std::vector<int32_t> ids = greedy_ids();
    const std::size_t at = new_token(ids);
    ASSERT_GT(at, 0U);
    tiny.stop_ids = {};
    tiny.eos = static_cast<uint32_t>(ids[at]);
    write_files();
    const Answer a = gguf();
    EXPECT_EQ(a.summary.value("generated_tokens", 0U), at + 1);
    EXPECT_EQ(a, twin());
}

// The folder of the file is the default for its text files.
TEST_F(GenerateGguf, TakesTheTextFilesBesideTheFile) {
    write_files();
    tiny.write_text_files(dir.path());
    const Answer a = answer(generate({"--model", (dir / "tiny.gguf").string()}, {"--chat"}));
    EXPECT_EQ(a, twin({"--chat"}));
}

// generate must end with `code` and a message that holds every string of `says`.
void expect_refusal(const RunResult& r, int code, const Strings& says) {
    EXPECT_EQ(r.code, code) << r.err;
    EXPECT_EQ(r.out, "");
    for (const std::string& s : says) {
        EXPECT_NE(r.err.find(s), std::string::npos) << s << " is not in: " << r.err;
    }
}

TEST_F(GenerateGguf, RefusesAFileWithoutATokenizer) {
    write_files();
    fs::remove(dir / "text" / "tokenizer.json");
    expect_refusal(generate(gguf_flags(), {}), ulie::app::kExitModelLoad,
                   {"tokenizer.json", "--tokenizer"});
}

TEST_F(GenerateGguf, RefusesTheTokenizerOfAnotherModel) {
    tiny.tokens[70] = "other";
    write_files();
    expect_refusal(generate(gguf_flags(), {}), ulie::app::kExitModelLoad, {"id 70", "other"});
}

TEST_F(GenerateGguf, RefusesATokenizerFolderWithASafetensorsModel) {
    write_files();
    expect_refusal(generate(join(twin_flags(), {"--tokenizer", (dir / "text").string()}), {}),
                   ulie::app::kExitUsage, {"--tokenizer"});
}

TEST_F(GenerateGguf, RefusesWhatItCannotRunByName) {
    struct Case {
        std::function<void(GgufBuilder&)> more;
        Strings says;
    };

    const std::vector<Case> cases = {
        {.more = [](GgufBuilder& b) { b.kv_u32("qwen3.attention.sliding_window", 4096); },
         .says = {"tiny.gguf", "qwen3.attention.sliding_window", "attention.head_count_kv"}},
        {.more = [](GgufBuilder& b) { b.kv_u32("split.count", 2); },
         .says = {"split.count", "llama-gguf-split --merge"}},
        // 23 is IQ4_XS, which the reader has no name for.
        {.more = [](GgufBuilder& b) { b.tensor({.name = "x", .ne = {256}, .type = 23}); },
         .says = {"tensor 'x'", "23", "Q4_K", "Q8_0"}},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.says.back());
        tiny.more = c.more;
        write_files();
        expect_refusal(generate(gguf_flags(), {}), ulie::app::kExitModelLoad, c.says);
    }
}

TEST_F(GenerateGguf, RefusesAFileOfAnotherFormat) {
    write_files();
    ulie::loader::testing::write_text(dir / "tiny.gguf", "PK, not a model");
    expect_refusal(generate(gguf_flags(), {}), ulie::app::kExitModelLoad, {"tiny.gguf", "GGUF"});
}

// The length is checked before any weight is read.
TEST_F(GenerateGguf, RefusesMoreTokensThanTheContextHolds) {
    tiny.context = 16;
    tiny.more = [](GgufBuilder& b) {
        b.tensor({.name = "extra.weight", .ne = {4}, .type = 0, .nbytes = 16});
    };
    write_files();
    expect_refusal(generate(gguf_flags(), {}), ulie::app::kExitUsage,
                   {"max_position_embeddings 16"});
}

TEST_F(GenerateGguf, RefusesANamedGpu) {
    write_files();
    expect_refusal(generate(gguf_flags(), {"--device", "cuda:0"}), ulie::app::kExitUnsupported,
                   {"--device cuda:0", "--device cpu"});
}

}  // namespace
