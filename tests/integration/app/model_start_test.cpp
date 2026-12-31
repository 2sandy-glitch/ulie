// SPDX-License-Identifier: Apache-2.0
// model_start_test.cpp: what the start of a GGUF model tells its user (RFC-0009): the files, the
// stop ids and where they come from, the size of the FP32 weights, what of the file is not used,
// and which setting makes the KV cache fit.

#include "model_start.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "gguf_command_util.h"
#include "models/cpu/host_memory_fit.h"
#include "models/model_files.h"
#include "ops/device_registry.h"
#include "test_devices.h"
#include "ulie/model_config.h"
#include "ulie/status.h"
#include "ulie/tokenizer.h"

namespace {

using nlohmann::json;
using ulie::Result;
using ulie::Status;
using ulie::ops::ProbeResult;

class GgufStart : public ulie::app::testing::GgufCommandTest {
protected:
    // Runs the checks before the weights and returns the log lines with this message.
    std::vector<json> lines(const std::string& msg) {
        write_files();
        const auto files = ulie::models::find_model_files(dir / "tiny.gguf", dir / "text");
        auto model = ulie::app::open_text_model(files.value());
        auto tok = ulie::tokenizer::Tokenizer::open(dir / "text" / "tokenizer.json");
        EXPECT_TRUE(model.ok()) << model.status().to_string();
        EXPECT_TRUE(tok.ok()) << tok.status().to_string();
        if (!model.ok() || !tok.ok()) {
            return {};
        }
        ulie_test::CapturedLog log;
        const Status s = ulie::app::check_text(*model, *tok, *log.logger());
        EXPECT_TRUE(s.ok()) << s.to_string();
        return log.with_msg(msg);
    }
};

TEST_F(GgufStart, OneLineSaysWhatTheModelIsMadeOf) {
    tiny.eos = 5;
    tiny.stop_ids = {257, 5};
    const std::vector<json> found = lines("gguf model");
    ASSERT_EQ(found.size(), 1U);
    const json& line = found[0];
    EXPECT_EQ(line["level"], "info");
    EXPECT_EQ(line["file"], (dir / "tiny.gguf").string());
    EXPECT_EQ(line["tokenizer"], (dir / "text").string());
    EXPECT_EQ(line["stop_ids"], "257, 5");
    EXPECT_EQ(line["stop_ids_from"], "generation_config.json");
    // Embedding and 7 matrices per layer; 4 norms per layer and the last one.
    EXPECT_EQ(line["tensor_types"], "F32: 9, Q8_0: 15");
    // The embedding, two layers (q, o, gate, up, down; k, v; norms) and the last norm, as FP32.
    constexpr int kValues = (288 * 64) + 2 * ((5 * 128 * 64) + (2 * 64 * 64) + 192) + 64;
    EXPECT_EQ(line["f32_weights_bytes"], kValues * 4);
    EXPECT_EQ(line["file_bytes"], std::filesystem::file_size(dir / "tiny.gguf"));
}

TEST_F(GgufStart, WarnsWhenTheEndOfTextIdOfTheFileDoesNotStop) {
    tiny.eos = 5;
    tiny.stop_ids = {257};
    const std::vector<json> found = lines("the GGUF file's eos id does not stop the text");
    ASSERT_EQ(found.size(), 1U);
    EXPECT_EQ(found[0]["level"], "warn");
    EXPECT_EQ(found[0]["eos"], 5);
    EXPECT_EQ(found[0]["stop_ids"], "257");
}

TEST_F(GgufStart, NoWarningWhenItDoes) {
    EXPECT_TRUE(lines("the GGUF file's eos id does not stop the text").empty());
}

TEST_F(GgufStart, SaysThatTheChatTemplateOfTheFileIsNotUsed) {
    EXPECT_EQ(lines("the GGUF file's own chat template differs and is not used").size(), 1U);
}

TEST_F(GgufStart, SaysNothingAboutTheSameChatTemplate) {
    tiny.file_template = ulie::models::cpu::testing::kTinyTemplate;
    EXPECT_TRUE(lines("the GGUF file's own chat template differs and is not used").empty());
}

// The KV cache of Qwen3-0.6B: 28 layers, keys and values, 8 heads of 128 FP32 numbers.
constexpr uint64_t kMiB = uint64_t{1} << 20U;
constexpr uint64_t kTokenBytes = uint64_t{28} * 2 * 8 * 128 * 4;

ulie::models::ModelConfig small_qwen() {
    ulie::models::ModelConfig config;
    config.num_hidden_layers = 28;
    config.num_key_value_heads = 8;
    config.head_dim = 128;
    return config;
}

TEST(KvNeed, OfServeIsTheSettingAndTheFixIsASmallerOne) {
    const ulie::models::cpu::KvNeed kv = ulie::app::serve_kv(small_qwen(), 2048);
    ASSERT_TRUE(kv.setting);
    EXPECT_EQ(kv.bytes, 2048 * kMiB);
    // 970 MiB hold 277 blocks of 16 tokens.
    EXPECT_EQ(kv.setting((970 * kMiB) + 5), "kv-cache-mib 970 (4432 tokens)");
    EXPECT_EQ(kv.setting(112 * kMiB), "kv-cache-mib 112 (512 tokens)");
    EXPECT_EQ(kv.setting((112 * kMiB) - 1), "") << "too little context to be of use";
}

// Who asks for a small cache is offered a smaller one.
TEST(KvNeed, OfServeWithASmallCache) {
    const ulie::models::cpu::KvNeed kv = ulie::app::serve_kv(small_qwen(), 14);  // 64 tokens
    ASSERT_TRUE(kv.setting);
    EXPECT_EQ(kv.setting(14 * kMiB), "kv-cache-mib 14 (64 tokens)");
    EXPECT_EQ(kv.setting(13 * kMiB), "");
}

TEST(KvNeed, OfGenerateIsThePromptAndTheNewTokens) {
    // The last new token is never read, so 10 + 100 - 1 tokens, in blocks of 16.
    const ulie::models::cpu::KvNeed kv = ulie::app::generate_kv(small_qwen(), 10, 100);
    ASSERT_TRUE(kv.setting);
    EXPECT_EQ(kv.bytes, 112 * kTokenBytes);
    EXPECT_EQ(kv.setting(96 * kTokenBytes), "max-new-tokens 87");
    EXPECT_EQ(kv.setting((96 * kTokenBytes) - 1), "max-new-tokens 71");
    EXPECT_EQ(kv.setting((16 * kTokenBytes) - 1), "");
    EXPECT_EQ(ulie::app::generate_kv(small_qwen(), 17, 1).setting(16 * kTokenBytes), "")
        << "the prompt alone is too long";
}

// The device rule, with made-up GPUs.
Result<ProbeResult> one_gpu() {
    ProbeResult r;
    r.devices.push_back(
        std::make_unique<ulie_test::FakeDevice>("cuda:0", ulie_test::fake_cuda_caps(8, 6)));
    return r;
}

Result<ProbeResult> no_gpu() {
    return ProbeResult{.devices = {}, .note = "no NVIDIA driver found"};
}

Result<ProbeResult> broken_driver() {
    return Status::device_error("cudaGetDeviceCount failed: cudaErrorUnknown");
}

constexpr const char* kNotUsed = "a GGUF model runs on the CPU for now; the GPU is not used";

TEST(GgufDevice, AutoWarnsAboutAGpuThatStaysUnused) {
    ulie_test::CapturedLog log;
    for (const char* device : {"auto", ""}) {
        const Status s = ulie::app::check_gguf_device(device, {.backend = "cuda", .probe = one_gpu},
                                                      *log.logger());
        EXPECT_TRUE(s.ok()) << s.to_string();
    }
    const std::vector<json> lines = log.with_msg(kNotUsed);
    ASSERT_EQ(lines.size(), 2U);
    EXPECT_EQ(lines[0]["level"], "warn");
    EXPECT_EQ(lines[0]["gpu"], "cuda:0");
    EXPECT_NE(lines[0]["hint"].get<std::string>().find("safetensors"), std::string::npos);
}

TEST(GgufDevice, SaysNothingWhenNoGpuIsLeftOut) {
    ulie_test::CapturedLog log;
    const auto ok = [&log](const char* device, Result<ProbeResult> (*probe)()) {
        return ulie::app::check_gguf_device(device, {.backend = "cuda", .probe = probe},
                                            *log.logger())
            .ok();
    };
    EXPECT_TRUE(ok("cpu", one_gpu));
    EXPECT_TRUE(ok("auto", no_gpu));
    EXPECT_TRUE(ok("auto", broken_driver));
    EXPECT_TRUE(ok("auto", nullptr));  // a CPU build
    EXPECT_TRUE(log.with_msg(kNotUsed).empty());
}

TEST(GgufDevice, ANamedGpuIsRefusedAlsoWhenItIsThere) {
    ulie_test::CapturedLog log;
    for (const std::string device : {"cuda:0", "hip:1"}) {
        const Status s = ulie::app::check_gguf_device(device, {.backend = "cuda", .probe = one_gpu},
                                                      *log.logger());
        EXPECT_EQ(s.code(), ulie::ErrorCode::kUnsupported);
        const std::string m(s.message());
        for (const std::string& part :
             {"--device " + device, std::string("--device cpu"), std::string("safetensors")}) {
            EXPECT_NE(m.find(part), std::string::npos) << part << " is not in: " << m;
        }
    }
}

}  // namespace
