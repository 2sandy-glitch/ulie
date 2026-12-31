// SPDX-License-Identifier: Apache-2.0
// memory_fit_test.cpp: a model that cannot fit is refused before it is loaded, with settings that
// do fit, and a model that would fit is not (T49, D32, NFR-R01). The devices are made up: a free
// and a total size, and a driver that says yes or no.

#include "models/memory_fit.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "models/memory_plan.h"
#include "models_test_util.h"
#include "ulie/dtype.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace {

using ulie::DType;
using ulie::ErrorCode;
using ulie::Status;
using ulie::models::check_memory_fit;
using ulie::models::DeviceMemory;
using ulie::models::explain_out_of_memory;
using ulie::models::FitOption;
using ulie::models::Int4Layout;
using ulie::models::kDriverReserve;
using ulie::models::largest_kv_cache_mib;
using ulie::models::MemoryPlan;
using ulie::models::MemorySettings;
using ulie::models::ModelConfig;
using ulie::models::options_that_fit;
using ulie::models::plan_memory;
using ulie::models::with_kv_cache;

constexpr uint64_t kMiB = uint64_t{1} << 20U;

// The RTX 3050 (6 GB) under WSL2, as cudaMemGetInfo reports it when idle.
constexpr uint64_t kFree3050 = 5'403'312'128U;
constexpr uint64_t kTotal3050 = 6'441'926'656U;

ModelConfig model(std::string_view sample,
                  const nlohmann::json& changes = nlohmann::json::object()) {
    nlohmann::json json = ulie::models::testing::sample_json(sample);
    json.update(changes);
    const auto config = ulie::models::parse_model_config(json.dump());
    EXPECT_TRUE(config.ok()) << config.status().to_string();
    return config.ok() ? *config : ModelConfig{};
}

ModelConfig qwen3_06b() {
    return model("qwen3-0.6b.config.json");
}

ModelConfig qwen25_3b() {
    return model("qwen2.5-0.5b-instruct.config.json", {{"hidden_size", 2048},
                                                       {"intermediate_size", 11008},
                                                       {"num_attention_heads", 16},
                                                       {"num_hidden_layers", 36}});
}

// The defaults of `ulie serve`: steps of 2048 tokens and 64 sequences, kv-cache-mib 2048.
MemorySettings serve_settings(const ModelConfig& config, DType weights, DType kv = DType::kF32,
                              uint64_t kv_mib = 2048) {
    const MemorySettings s{.weight_dtype = weights,
                           .kv_dtype = kv,
                           .max_tokens = 2048,
                           .max_seqs = 64,
                           .max_blocks_per_seq = 1U << 20U,  // with_kv_cache cuts it to the cache
                           .block_size = 16,
                           .split_kv_chunk = 256};
    return with_kv_cache(config, s, kv_mib);
}

MemoryPlan plan_of(const ModelConfig& config, const MemorySettings& settings) {
    const auto plan = plan_memory(config, settings);
    EXPECT_TRUE(plan.ok()) << plan.status().to_string();
    return plan.ok() ? *plan : MemoryPlan{};
}

// A device whose driver answers `yes` to every request and keeps what it was asked for.
struct FakeDriver {
    explicit FakeDriver(bool yes) : answer(yes) {}

    DeviceMemory memory(uint64_t free, uint64_t total) {
        return {.device = "fake:0", .free = free, .total = total, .try_alloc = [this](uint64_t n) {
                    asked.push_back(n);
                    return answer;
                }};
    }

    bool answer;
    std::vector<uint64_t> asked;
};

// Log lines as parsed JSON.
struct Lines {
    Lines() {
        ulie::LogOptions options;
        options.sink = [this](std::string_view line) {
            all.push_back(nlohmann::json::parse(line));
        };
        logger.configure(options);
    }

    [[nodiscard]] std::vector<nlohmann::json> at_level(std::string_view level) const {
        std::vector<nlohmann::json> out;
        std::copy_if(all.begin(), all.end(), std::back_inserter(out), [&](const auto& j) {
            return j.at("level").template get<std::string>() == level;
        });
        return out;
    }

    std::vector<nlohmann::json> all;
    ulie::Logger logger;
};

bool has(std::string_view text, std::string_view part) {
    return text.find(part) != std::string_view::npos;
}

TEST(MemoryFit, KvCacheSizeSetsTheBlocksAndTheLongestContext) {
    const ModelConfig config = qwen3_06b();
    MemorySettings s{.max_blocks_per_seq = 2561, .block_size = 16};  // 40960 tokens
    s = with_kv_cache(config, s, 512);
    EXPECT_EQ(s.num_blocks, 146U);  // as `ulie serve` logs for kv-cache-mib 512
    EXPECT_EQ(s.max_blocks_per_seq, 147U);
    s = with_kv_cache(config, s, 100'000);  // no longer cut by the cache: the model's own limit
    EXPECT_EQ(s.max_blocks_per_seq, 2561U);
    // A context that the cache does not cut stays as it is.
    s = with_kv_cache(config, {.max_blocks_per_seq = 10, .num_blocks = 100, .block_size = 16}, 512);
    EXPECT_EQ(s.max_blocks_per_seq, 10U);
}

TEST(MemoryFit, AModelThatFitsToTheByteIsAccepted) {
    const ModelConfig config = qwen3_06b();
    const MemorySettings s = serve_settings(config, DType::kBF16);
    const uint64_t need = plan_of(config, s).total();
    FakeDriver driver(false);
    EXPECT_TRUE(check_memory_fit(config, s, driver.memory(need, need), nullptr).ok());
    EXPECT_TRUE(driver.asked.empty()) << "the driver is asked only when the plan is over `free`";

    const Status refused = check_memory_fit(config, s, driver.memory(need - 1, need), nullptr);
    EXPECT_EQ(refused.code(), ErrorCode::kResourceExhausted);
    EXPECT_EQ(driver.asked, std::vector<uint64_t>{need});
}

TEST(MemoryFit, ADriverThatHandsOutMoreThanItReportsIsBelieved) {
    const ModelConfig config = qwen25_3b();
    const MemorySettings s = serve_settings(config, DType::kI8);
    ASSERT_GT(plan_of(config, s).total(), kFree3050);
    ASSERT_LT(plan_of(config, s).total(), kTotal3050);
    FakeDriver driver(true);
    Lines log;
    EXPECT_TRUE(
        check_memory_fit(config, s, driver.memory(kFree3050, kTotal3050), &log.logger).ok());
    ASSERT_EQ(log.at_level("warn").size(), 1U);
    EXPECT_TRUE(has(log.at_level("warn")[0].dump(), "system memory"));
    EXPECT_TRUE(has(log.at_level("warn")[0].dump(), "kv-cache-mib")) << "says what surely fits";
}

TEST(MemoryFit, AModelLargerThanTheDeviceIsRefusedWithoutAsking) {
    const ModelConfig config = qwen25_3b();
    FakeDriver driver(true);  // WSL2 would hand out system memory for the rest
    const Status s = check_memory_fit(config, serve_settings(config, DType::kBF16),
                                      driver.memory(kFree3050, kTotal3050), nullptr);
    EXPECT_EQ(s.code(), ErrorCode::kResourceExhausted);
    EXPECT_TRUE(driver.asked.empty());
}

// llama.cpp shared the layers out by free memory and got NaN when every device had 0 bytes free
// (its issue 27440).
TEST(MemoryFit, NoFreeMemoryAtAll) {
    const ModelConfig config = qwen3_06b();
    const MemorySettings s = serve_settings(config, DType::kBF16);
    EXPECT_EQ(*largest_kv_cache_mib(config, s, 0), 0U);
    const auto options = options_that_fit(config, s, 0);
    ASSERT_TRUE(options.ok()) << options.status().to_string();
    EXPECT_TRUE(options->empty());
    for (const uint64_t total : {kTotal3050, uint64_t{0}}) {  // 0: the driver does not say
        FakeDriver driver(false);
        Lines log;
        const Status refused = check_memory_fit(config, s, driver.memory(0, total), &log.logger);
        EXPECT_EQ(refused.code(), ErrorCode::kResourceExhausted) << refused.to_string();
        EXPECT_TRUE(
            has(refused.message(), "0 of " + std::to_string(total / kMiB) + " MiB are free"))
            << refused.message();
        EXPECT_TRUE(has(refused.message(), "smaller model")) << refused.message();
        ASSERT_EQ(log.all.size(), 1U);
        for (const char* key : {"free_bytes", "max_kv_cache_mib", "max_kv_tokens"}) {
            EXPECT_EQ(log.all[0].at(key).get<int64_t>(), 0) << key;
        }
    }
    // The driver has the last word here too (WSL2 reports less than it gives).
    FakeDriver driver(true);
    EXPECT_TRUE(check_memory_fit(config, s, driver.memory(0, kTotal3050), nullptr).ok());
    EXPECT_EQ(driver.asked, std::vector<uint64_t>{plan_of(config, s).total()});
}

// A driver can report more free memory than the device has in total: with integrated GPUs the
// total was the outdated number (llama.cpp's issue 29277). So `free` alone lets a model in.
TEST(MemoryFit, MoreFreeThanTotalMemory) {
    const ModelConfig config = qwen3_06b();
    const MemorySettings s = serve_settings(config, DType::kBF16);
    const uint64_t need = plan_of(config, s).total();
    FakeDriver driver(false);
    EXPECT_TRUE(check_memory_fit(config, s, driver.memory(need, need / 2), nullptr).ok());
    EXPECT_TRUE(driver.asked.empty());
    // Over both, it is larger than the device: refused with both numbers, without asking.
    const Status refused = check_memory_fit(config, s, driver.memory(need - 1, need / 2), nullptr);
    EXPECT_EQ(refused.code(), ErrorCode::kResourceExhausted);
    EXPECT_TRUE(driver.asked.empty());
    EXPECT_TRUE(has(refused.message(), std::to_string((need - 1) / kMiB) + " of " +
                                           std::to_string(need / 2 / kMiB) + " MiB are free"))
        << refused.message();
}

TEST(MemoryFit, TheRefusalSaysWhatIsNeededWhatIsFreeAndWhatFits) {
    const ModelConfig config = qwen25_3b();
    const MemorySettings wanted = serve_settings(config, DType::kBF16);
    FakeDriver driver(true);
    const Status s =
        check_memory_fit(config, wanted, driver.memory(kFree3050, kTotal3050), nullptr);
    const std::string text(s.message());
    // Needed amounts are rounded up to MiB, free ones down.
    for (const char* part : {"fake:0", "weights 5887 MiB (bf16)", "KV cache 2048 MiB (f32)",
                             "workspace 370 MiB", "5153 of 6143 MiB", "gpu-weight-dtype int8",
                             "gpu-kv-dtype int8", "kv-cache-mib", "tokens"}) {
        EXPECT_TRUE(has(text, part)) << part << " is not in: " << text;
    }
}

TEST(MemoryFit, EveryOptionFitsAndHoldsMoreThanTheOnesBefore) {
    for (const ModelConfig& config : {qwen3_06b(), qwen25_3b()}) {
        for (const DType weights : {DType::kF32, DType::kBF16, DType::kI8}) {
            for (const DType kv : {DType::kF32, DType::kI8}) {
                const MemorySettings wanted = serve_settings(config, weights, kv, 8192);
                for (uint64_t free = 512 * kMiB; free < 10'000 * kMiB; free += 700 * kMiB) {
                    const auto options = options_that_fit(config, wanted, free);
                    ASSERT_TRUE(options.ok()) << options.status().to_string();
                    uint64_t before = 0;
                    for (const FitOption& o : *options) {
                        EXPECT_LE(plan_of(config, o.settings).in_pages + kDriverReserve, free);
                        EXPECT_GT(o.tokens(), before);
                        EXPECT_GE(o.tokens(), 512U);
                        before = o.tokens();
                    }
                }
            }
        }
    }
}

TEST(MemoryFit, TheLargestKvCacheIsTheLargest) {
    const ModelConfig config = qwen3_06b();
    for (const DType kv : {DType::kF32, DType::kI8}) {
        const MemorySettings s = serve_settings(config, DType::kBF16, kv);
        const auto needs = [&](uint64_t mib) {
            return plan_of(config, with_kv_cache(config, s, mib)).in_pages + kDriverReserve;
        };
        const auto mib = largest_kv_cache_mib(config, s, kFree3050);
        ASSERT_TRUE(mib.ok());
        EXPECT_GT(*mib, 3000U);
        EXPECT_LE(needs(*mib), kFree3050);
        EXPECT_GT(needs(*mib + 8), kFree3050);  // a KV block is 3.5 MiB, a page 2 MiB
        EXPECT_EQ(*largest_kv_cache_mib(config, s, 1024 * kMiB), 0U) << "no room for the weights";
    }
}

TEST(MemoryFit, OptionsKeepWhatFitsAndChangeOneThingAtATime) {
    // Only the KV cache is too large: the first option changes nothing else.
    const ModelConfig small = qwen3_06b();
    auto options =
        options_that_fit(small, serve_settings(small, DType::kBF16, DType::kF32, 8192), kFree3050);
    ASSERT_TRUE(options.ok());
    ASSERT_GE(options->size(), 2U);
    EXPECT_EQ((*options)[0].settings.weight_dtype, DType::kBF16);
    EXPECT_EQ((*options)[0].settings.kv_dtype, DType::kF32);
    EXPECT_GT((*options)[0].kv_cache_mib, 3000U);
    EXPECT_EQ((*options)[1].settings.weight_dtype, DType::kBF16);
    EXPECT_EQ((*options)[1].settings.kv_dtype, DType::kI8);

    // The weights are too large: int8 weights, and the KV cache as large as asked for.
    const ModelConfig large = qwen25_3b();
    options =
        options_that_fit(large, serve_settings(large, DType::kBF16, DType::kF32, 512), kFree3050);
    ASSERT_TRUE(options.ok());
    ASSERT_FALSE(options->empty());
    EXPECT_EQ((*options)[0].settings.weight_dtype, DType::kI8);
    EXPECT_EQ((*options)[0].settings.kv_dtype, DType::kF32);
    EXPECT_EQ((*options)[0].kv_cache_mib, 0U);
    EXPECT_EQ((*options)[0].settings.max_tokens, 2048U);

    // INT4 weights cannot be made smaller, so only the KV cache changes.
    MemorySettings int4 = serve_settings(large, DType::kF32, DType::kF32, 8192);
    int4.int4 = Int4Layout{.group_size = 128, .symmetric = true};
    options = options_that_fit(large, int4, kFree3050);
    ASSERT_TRUE(options.ok());
    ASSERT_EQ(options->size(), 2U);
    EXPECT_TRUE((*options)[1].settings.int4.has_value());
}

// A GPTQ or AWQ checkpoint stays in INT4, so the advice never names another weight type.
TEST(MemoryFit, AnInt4CheckpointKeepsItsWeights) {
    const ModelConfig config = qwen25_3b();
    MemorySettings s = serve_settings(config, DType::kI4, DType::kF32, 8192);
    s.int4 = Int4Layout{.group_size = 128, .symmetric = true};
    FakeDriver driver(false);
    const Status refused =
        check_memory_fit(config, s, driver.memory(kFree3050, kTotal3050), nullptr);
    EXPECT_EQ(refused.code(), ErrorCode::kResourceExhausted) << refused.to_string();
    EXPECT_TRUE(has(refused.message(), "MiB (int4)")) << refused.message();
    EXPECT_TRUE(has(refused.message(), "kv-cache-mib")) << refused.message();
    EXPECT_FALSE(has(refused.message(), "gpu-weight-dtype")) << refused.message();
}

TEST(MemoryFit, SmallerStepsAreTheLastResort) {
    // int8 weights of 3406 MiB: with steps of 2048 tokens (359 MiB) nothing is left for a cache.
    const ModelConfig config = qwen25_3b();
    const auto options = options_that_fit(config, serve_settings(config, DType::kBF16),
                                          (3406 + 359 + 60) * kMiB + kDriverReserve);
    ASSERT_TRUE(options.ok());
    ASSERT_FALSE(options->empty());
    EXPECT_EQ((*options)[0].settings.max_tokens, 512U);
    EXPECT_EQ((*options)[0].settings.max_seqs, 8U);
}

TEST(MemoryFit, SaysSoWhenNothingFits) {
    const ModelConfig config = qwen25_3b();
    FakeDriver driver(false);
    const Status s = check_memory_fit(config, serve_settings(config, DType::kBF16),
                                      driver.memory(2048 * kMiB, 4096 * kMiB), nullptr);
    EXPECT_EQ(s.code(), ErrorCode::kResourceExhausted);
    EXPECT_TRUE(has(s.message(), "smaller model")) << s.message();
}

TEST(MemoryFit, LogsThePlanBeforeLoading) {
    const ModelConfig config = qwen3_06b();
    const MemorySettings settings = serve_settings(config, DType::kBF16, DType::kF32, 512);
    const MemoryPlan plan = plan_of(config, settings);
    FakeDriver driver(false);
    Lines log;
    ASSERT_TRUE(
        check_memory_fit(config, settings, driver.memory(kFree3050, kTotal3050), &log.logger).ok());
    ASSERT_EQ(log.all.size(), 1U);
    const nlohmann::json& line = log.all[0];
    EXPECT_EQ(line.at("msg").get<std::string>(), "memory plan");
    EXPECT_EQ(line.at("device").get<std::string>(), "fake:0");
    EXPECT_EQ(line.at("weights_bytes").get<uint64_t>(), plan.weights);
    EXPECT_EQ(line.at("kv_bytes").get<uint64_t>(), plan.kv);
    EXPECT_EQ(line.at("workspace_bytes").get<uint64_t>(), plan.workspace);
    EXPECT_EQ(line.at("total_bytes").get<uint64_t>(), plan.total());
    EXPECT_EQ(line.at("free_bytes").get<uint64_t>(), kFree3050);
    EXPECT_EQ(line.at("kv_bytes_per_token").get<uint64_t>(), 229'376U);  // 224 KiB
    EXPECT_EQ(line.at("kv_block_size").get<uint64_t>(), 16U);
    EXPECT_EQ(line.at("kv_blocks").get<uint64_t>(), 146U);
    EXPECT_EQ(line.at("kv_tokens").get<uint64_t>(), 2336U);
    const uint64_t most = *largest_kv_cache_mib(config, settings, kFree3050);
    EXPECT_EQ(line.at("max_kv_cache_mib").get<uint64_t>(), most);
    EXPECT_EQ(line.at("max_kv_tokens").get<uint64_t>(),
              with_kv_cache(config, settings, most).num_blocks * 16);
}

TEST(MemoryFit, AFailedAllocationGetsTheSameAdvice) {
    const ModelConfig config = qwen3_06b();
    const MemorySettings settings = serve_settings(config, DType::kBF16, DType::kF32, 4096);
    FakeDriver driver(false);
    const DeviceMemory memory = driver.memory(kFree3050, kTotal3050);
    const Status s =
        explain_out_of_memory(Status::resource_exhausted("fake:0: device alloc of 9 bytes failed"),
                              config, settings, memory);
    EXPECT_EQ(s.code(), ErrorCode::kResourceExhausted);
    EXPECT_TRUE(has(s.message(), "device alloc of 9 bytes failed")) << s.message();
    EXPECT_TRUE(has(s.message(), "KV cache 4095 MiB (f32)")) << s.message();
    EXPECT_TRUE(has(s.message(), "kv-cache-mib")) << s.message();

    const Status other = Status::not_found("no such tensor");
    EXPECT_EQ(explain_out_of_memory(other, config, settings, memory), other);
    EXPECT_TRUE(explain_out_of_memory({}, config, settings, memory).ok());
}

TEST(MemoryFit, ABadSettingIsReportedAsSuch) {
    FakeDriver driver(true);
    EXPECT_EQ(
        check_memory_fit(qwen3_06b(), {.kv_dtype = DType::kBF16}, driver.memory(1, 1), nullptr)
            .code(),
        ErrorCode::kInvalidArgument);
}

}  // namespace
