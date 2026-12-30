// SPDX-License-Identifier: Apache-2.0
// host_memory_fit_test.cpp: the memory check of the CPU path (RFC-0009), with made-up sizes.

#include "models/cpu/host_memory_fit.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "backends/cpu/attention/paged_kv.h"
#include "backends/cpu/usable_memory.h"
#include "test_devices.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace {

using ulie::ErrorCode;
using ulie::Status;
using ulie::cpu::UsableMemory;
using ulie::models::ModelConfig;
using ulie::models::cpu::check_host_memory;
using ulie::models::cpu::f32_kv_bytes;
using ulie::models::cpu::HostMemoryPlan;

constexpr uint64_t kMiB = uint64_t{1} << 20U;
constexpr uint64_t kMost = std::numeric_limits<uint64_t>::max();

UsableMemory free_mib(uint64_t free, uint64_t total = 14000) {
    return {.total = total * kMiB, .available = free * kMiB};
}

// No setting helps.
std::string none(uint64_t /*kv_bytes*/) {
    return "";
}

class HostMemoryFit : public ::testing::Test {
protected:
    Status check(const HostMemoryPlan& plan, const UsableMemory& memory,
                 const ulie::models::cpu::KvSetting& setting = none) {
        return check_host_memory(plan, memory, setting, *log.logger());
    }

    ulie_test::CapturedLog log;  // NOLINT(*-non-private-member-*): test fixture
};

TEST_F(HostMemoryFit, KvBytesAreThoseOfTheCache) {
    ModelConfig config;
    config.num_hidden_layers = 28;
    config.num_key_value_heads = 8;
    config.head_dim = 128;
    const ulie::cpu::CpuKvLayout layout{
        .num_layers = 28, .num_blocks = 1, .block_size = 16, .kv_heads = 8, .head_dim = 128};
    EXPECT_EQ(f32_kv_bytes(config, 16), layout.bytes_per_block());
    EXPECT_EQ(f32_kv_bytes(config, 4096), 256 * layout.bytes_per_block());
    EXPECT_EQ(f32_kv_bytes(config, 0), 0U);
}

TEST_F(HostMemoryFit, KvBytesNeverWrap) {
    ModelConfig config;
    config.num_hidden_layers = 1 << 20;
    config.num_key_value_heads = 1 << 20;
    config.head_dim = 1 << 20;
    EXPECT_EQ(f32_kv_bytes(config, 1), uint64_t{1} << 63U);
    EXPECT_EQ(f32_kv_bytes(config, 2), kMost);
    EXPECT_EQ(f32_kv_bytes(config, kMost), kMost);
}

TEST_F(HostMemoryFit, TheLastByteCounts) {
    const HostMemoryPlan plan{.weights = 1000, .kv = 24};
    EXPECT_TRUE(check(plan, {.total = 5000, .available = 1024}).ok());
    EXPECT_EQ(check(plan, {.total = 5000, .available = 1023}).code(),
              ErrorCode::kResourceExhausted);
}

// Sizes from a hostile config must not wrap round to a small sum.
TEST_F(HostMemoryFit, HugeSizesAreRefused) {
    EXPECT_EQ(check({.weights = kMost, .kv = 2}, free_mib(3500)).code(),
              ErrorCode::kResourceExhausted);
    EXPECT_EQ(check({.weights = kMost, .kv = kMost}, free_mib(3500)).code(),
              ErrorCode::kResourceExhausted);
}

// The same words as the check of the GPU. The setting leaves 256 MiB for everything not counted.
TEST_F(HostMemoryFit, SaysWhatIsNeededWhatIsFreeAndWhatFits) {
    uint64_t room = 0;
    const Status s = check({.weights = (2273 * kMiB) + 1, .kv = 2048 * kMiB}, free_mib(3500),
                           [&room](uint64_t kv_bytes) {
                               room = kv_bytes;
                               return std::string("kv-cache-mib 970 (4432 tokens)");
                           });
    EXPECT_EQ(s.code(), ErrorCode::kResourceExhausted);
    EXPECT_EQ(s.message(),
              "cpu: the model does not fit. It needs 4322 MiB: weights 2274 MiB (f32), KV cache "
              "2048 MiB (f32). 3500 of 14000 MiB are free; settings that fit: kv-cache-mib 970 "
              "(4432 tokens)");
    EXPECT_EQ(room, (971 * kMiB) - 1);  // 3500 - 256 - the weights
}

TEST_F(HostMemoryFit, WithoutASettingItAsksForASmallerModelOrMoreMemory) {
    const Status s = check({.weights = 4000 * kMiB, .kv = 10 * kMiB}, free_mib(3500));
    EXPECT_EQ(s.message(),
              "cpu: the model does not fit. It needs 4010 MiB: weights 4000 MiB (f32), KV cache "
              "10 MiB (f32). 3500 of 14000 MiB are free; use a smaller model or free some memory");
    const Status large = check({.weights = 14000 * kMiB, .kv = 1}, free_mib(3500));
    EXPECT_NE(large.message().find("; use a smaller model or a machine with more memory"),
              std::string::npos)
        << large.message();
}

// The fix is another one there: the machine may have plenty.
TEST_F(HostMemoryFit, InAContainerTheLimitIsNamed) {
    UsableMemory memory = free_mib(1000, 4500);
    memory.in_cgroup = true;
    const Status s = check({.weights = 4000 * kMiB, .kv = 10 * kMiB}, memory);
    EXPECT_EQ(s.message(),
              "cpu: the model does not fit. It needs 4010 MiB: weights 4000 MiB (f32), KV cache "
              "10 MiB (f32). 1000 of the 4500 MiB that this container or service may use are free; "
              "use a smaller model or raise the memory limit");
}

TEST_F(HostMemoryFit, UnknownFreeMemorySkipsTheCheckAndSaysSo) {
    EXPECT_TRUE(check({.weights = kMost, .kv = 0}, {.total = 100, .available = 0}).ok());
    const auto lines = log.with_msg("the free memory is unknown here; the memory check is skipped");
    ASSERT_EQ(lines.size(), 1U);
    EXPECT_EQ(lines[0]["level"], "info");
}

// The line that NFR-R01 asks for, with the names of the GPU's plan.
TEST_F(HostMemoryFit, ThePlanIsLogged) {
    EXPECT_TRUE(check({.weights = 4000, .kv = 500}, {.total = 9000, .available = 7000}).ok());
    const std::vector<nlohmann::json> lines = log.with_msg("memory plan");
    ASSERT_EQ(lines.size(), 1U);
    const nlohmann::json& line = lines[0];
    EXPECT_EQ(line["level"], "info");
    EXPECT_EQ(line["device"], "cpu");
    EXPECT_EQ(line["weights_bytes"], 4000);
    EXPECT_EQ(line["kv_bytes"], 500);
    EXPECT_EQ(line["total_bytes"], 4500);
    EXPECT_EQ(line["free_bytes"], 7000);
}

}  // namespace
