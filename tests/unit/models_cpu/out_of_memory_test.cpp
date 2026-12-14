// SPDX-License-Identifier: Apache-2.0
// out_of_memory_test.cpp: running out of memory gives a typed kResourceExhausted error, not a
// crash (T33). A forked child lowers its address-space limit (RLIMIT_AS) just above what it
// already uses, then loads a model whose FP32 weights do not fit, or makes a paged KV cache that
// does not fit. The same call with enough room must succeed in the same child, so the limit and
// not some other error is what the test sees.
//
// RLIMIT_AS is Linux only here (macOS does not enforce it) and sanitizers reserve terabytes of
// address space, so those builds skip. The engine-step path is covered on every build by
// engine_test.cpp (a kernel that throws std::bad_alloc).

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>

#include <gtest/gtest.h>

#include "backends/cpu/attention/paged_kv.h"
#include "loader_test_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "tiny_model_util.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

#if defined(__linux__)
#include <sys/resource.h>
#include <unistd.h>
#endif

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define ULIE_TEST_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define ULIE_TEST_SANITIZED 1
#endif
#endif

namespace {

using ulie::ErrorCode;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::write_text;
using ulie::models::cpu::LlamaCpuModel;

constexpr std::size_t kMiB = std::size_t{1} << 20U;

// One layer; FP32 weights about 44 MiB (embedding and LM head 8192 x 512 each).
constexpr const char* kConfig = R"({
  "architectures": ["LlamaForCausalLM"], "model_type": "llama",
  "vocab_size": 8192, "hidden_size": 512, "intermediate_size": 1024, "num_hidden_layers": 1,
  "num_attention_heads": 8, "num_key_value_heads": 8, "head_dim": 64,
  "max_position_embeddings": 128, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32"
})";

#if defined(__linux__) && !defined(ULIE_TEST_SANITIZED)
constexpr bool kCanLimit = true;

// Address space in use now (VmSize), from /proc/self/statm.
std::size_t address_space_bytes() {
    std::FILE* f = std::fopen("/proc/self/statm", "r");
    if (f == nullptr) {
        return 0;
    }
    unsigned long pages = 0;  // NOLINT(google-runtime-int): the fscanf type
    const int got = std::fscanf(f, "%lu", &pages);
    std::fclose(f);
    return got == 1 ? static_cast<std::size_t>(pages) * static_cast<std::size_t>(getpagesize()) : 0;
}

// Address space in use once it has stopped growing. Just after the death-test child starts, worker
// threads made at load time (a threaded BLAS library starts one per core) may still be mapping
// their buffers; if they do it after the limit is set, they use up the headroom and the test fails
// for a reason that is not the one it checks. Waits until VmSize has not changed for 200 ms
// (at most 5 s).
std::size_t settled_address_space_bytes() {
    using namespace std::chrono_literals;
    std::size_t last = address_space_bytes();
    int same = 0;
    for (int i = 0; i < 500 && same < 20; ++i) {
        std::this_thread::sleep_for(10ms);
        const std::size_t now = address_space_bytes();
        same = now == last ? same + 1 : 0;
        last = now;
    }
    return last;
}

// Lets this process map only `headroom` more bytes from now on.
void limit_address_space(std::size_t headroom) {
    const std::size_t in_use = settled_address_space_bytes();
    const rlimit lim{.rlim_cur = in_use + headroom, .rlim_max = in_use + headroom};
    if (setrlimit(RLIMIT_AS, &lim) != 0) {
        std::fputs("setrlimit failed\n", stderr);
        std::_Exit(3);
    }
}
#else
constexpr bool kCanLimit = false;

void limit_address_space(std::size_t) {
}
#endif

// Child exit codes: 0 the expected result, 1 a different one (the status goes to stderr).
[[noreturn]] void exit_with(const ulie::Status& s, ErrorCode want) {
    std::fprintf(stderr, "status: %s\n", s.to_string().c_str());
    std::_Exit(s.code() == want ? 0 : 1);
}

class OutOfMemory : public ::testing::Test {
protected:
    void SetUp() override {
        if (!kCanLimit) {
            GTEST_SKIP() << "needs RLIMIT_AS on Linux without ASan/TSan";
        }
        GTEST_FLAG_SET(death_test_style, "threadsafe");
    }
};

TEST_F(OutOfMemory, ModelLoadIsResourceExhausted) {
    const TempDir dir;
    write_text(dir / "config.json", kConfig);
    auto config = ulie::models::parse_model_config(kConfig);
    ASSERT_TRUE(config.ok()) << config.status().to_string();
    ulie::models::cpu::testing::write_model(*config, dir / "model.safetensors", true);
    const std::size_t file = std::filesystem::file_size(dir / "model.safetensors");

    // Room for the file and a little more, not for the 44 MiB of FP32 weights.
    EXPECT_EXIT(
        {
            limit_address_space(file + (8 * kMiB));
            exit_with(LlamaCpuModel::load(dir.path(), nullptr).status(),
                      ErrorCode::kResourceExhausted);
        },
        ::testing::ExitedWithCode(0), "out of memory: the FP32 weights");
    // The same load with room for the weights works.
    EXPECT_EXIT(
        {
            limit_address_space(file + (256 * kMiB));
            exit_with(LlamaCpuModel::load(dir.path(), nullptr).status(), ErrorCode::kOk);
        },
        ::testing::ExitedWithCode(0), "");
}

TEST_F(OutOfMemory, PagedKvCacheIsResourceExhausted) {
    // 2 layers x 2 (K and V) x 4096 blocks x 16 tokens x 8 heads x 128 floats = 1 GiB.
    const ulie::cpu::CpuKvLayout big{
        .num_layers = 2, .num_blocks = 4096, .block_size = 16, .kv_heads = 8, .head_dim = 128};
    ulie::cpu::CpuKvLayout small = big;
    small.num_blocks = 64;  // 16 MiB
    EXPECT_EXIT(
        {
            limit_address_space(64 * kMiB);
            exit_with(ulie::cpu::CpuPagedKvCache::create(big).status(),
                      ErrorCode::kResourceExhausted);
        },
        ::testing::ExitedWithCode(0), "paged KV: out of memory");
    EXPECT_EXIT(
        {
            limit_address_space(64 * kMiB);
            exit_with(ulie::cpu::CpuPagedKvCache::create(small).status(), ErrorCode::kOk);
        },
        ::testing::ExitedWithCode(0), "");
}

}  // namespace
