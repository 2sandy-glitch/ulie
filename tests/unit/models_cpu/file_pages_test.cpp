// SPDX-License-Identifier: Apache-2.0
// file_pages_test.cpp: loading a model on the CPU leaves nothing of its file in memory (RFC-0009,
// section 5). Only the FP32 copies are read later, so the peak is their size and not that plus the
// size of the file.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

#include <gtest/gtest.h>

#include "loader_test_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/cpu/weight_store.h"
#include "tiny_gguf_util.h"
#include "ulie/gguf.h"
#include "ulie/loader.h"
#include "ulie/model_config.h"

namespace {

using ulie::loader::testing::TempDir;
using ulie::models::cpu::WeightStore;
using ulie::models::cpu::testing::TinyGguf;

// Pages of mapped files that this process holds, in bytes; nullopt when the OS does not tell.
std::optional<int64_t> resident_file_bytes() {
    std::ifstream in("/proc/self/status");
    for (std::string line; std::getline(in, line);) {
        if (line.starts_with("RssFile:")) {
            return std::stoll(line.substr(8)) * 1024;
        }
    }
    return std::nullopt;
}

class FilePages : public ::testing::Test {
protected:
    void SetUp() override {
        if (!resident_file_bytes()) {
            GTEST_SKIP() << "no RssFile in /proc/self/status";
        }
        // Matrices of 4 MB in the GGUF file and 16 MB in the other one, as in a real model. Small
        // ones would not do: the kernel maps up to 64 KB around every page that is read.
        tiny.layers = 1;
        tiny.hidden = 1024;
        tiny.ffn = 4096;
    }

    // Checks that `load` leaves less than a quarter of the file in memory.
    template <class Load>
    static void expect_dropped(const std::filesystem::path& file, const Load& load) {
        const int64_t before = *resident_file_bytes();
        load();
        const int64_t left = *resident_file_bytes() - before;
        EXPECT_LT(left, static_cast<int64_t>(std::filesystem::file_size(file)) / 4) << file;
    }

    TinyGguf tiny;  // NOLINT(*-non-private-member-*): test fixture
    TempDir dir;    // NOLINT(*-non-private-member-*): test fixture
};

TEST_F(FilePages, OfAGgufFileAreDropped) {
    tiny.write_gguf(dir / "tiny.gguf");
    const auto model = ulie::models::cpu::open_gguf_model(dir / "tiny.gguf");
    ASSERT_TRUE(model.ok()) << model.status().to_string();
    expect_dropped(dir / "tiny.gguf", [&] {
        const auto store = WeightStore::load_gguf(model->config, *model->file);
        EXPECT_TRUE(store.ok()) << store.status().to_string();
    });
}

TEST_F(FilePages, OfASafetensorsFileAreDropped) {
    tiny.write_twin(dir / "twin");
    const auto config = ulie::models::load_model_config(dir / "twin");
    const auto source = ulie::loader::WeightSource::open_safetensors(dir / "twin");
    ASSERT_TRUE(config.ok() && source.ok());
    expect_dropped(dir / "twin" / "model.safetensors", [&] {
        const auto store = WeightStore::load(*config, **source);
        EXPECT_TRUE(store.ok()) << store.status().to_string();
    });
}

// The measurement works: reading brings the pages in, release() lets them go, and the bytes are
// the same when they are read again.
TEST_F(FilePages, OfATensorCanBeReadAgainAfterRelease) {
    tiny.write_gguf(dir / "tiny.gguf");
    const auto model = ulie::models::cpu::open_gguf_model(dir / "tiny.gguf");
    ASSERT_TRUE(model.ok()) << model.status().to_string();
    const auto size = static_cast<int64_t>(std::filesystem::file_size(dir / "tiny.gguf"));
    const auto sum = [&] {
        uint64_t total = 0;
        for (const auto& t : model->file->tensors()) {
            for (const std::byte b : model->file->bytes(t)) {
                total += static_cast<uint64_t>(b);
            }
        }
        return total;
    };
    const int64_t before = *resident_file_bytes();
    const uint64_t first = sum();
    EXPECT_GT(*resident_file_bytes() - before, size / 2);
    for (const auto& t : model->file->tensors()) {
        model->file->release(t);
    }
    EXPECT_LT(*resident_file_bytes() - before, size / 4);
    EXPECT_EQ(sum(), first);
    ulie::loader::GgufTensorInfo foreign = model->file->tensors()[0];
    foreign.offset = uint64_t{1} << 40U;
    model->file->release(foreign);  // of another file: ignored
}

}  // namespace
