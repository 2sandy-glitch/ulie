// SPDX-License-Identifier: Apache-2.0
// kv_ops_fuzz.cpp: libFuzzer target driving random KV cache operations (T12).

#include <cstddef>
#include <cstdint>

#include "kv_ops_driver.h"

// Byte 0 picks the pool size (1..32 blocks), byte 1 the block size (1..16); every following group
// of 9 bytes is one operation: op, then a and b as little-endian u32. After every operation the
// driver checks the full accounting invariant, the diff replay and the CSR export; any broken
// rule traps, and ASan/UBSan turn memory or arithmetic bugs into crashes.
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 2) {
        return 0;
    }
    const int32_t num_blocks = 1 + (data[0] % 32);
    const int32_t block_size = 1 + (data[1] % 16);
    auto manager =
        ulie::kv::KvManager::create({.num_blocks = num_blocks, .block_size = block_size});
    if (!manager.ok()) {
        __builtin_trap();
    }
    ulie::kv::testing::KvOpsDriver driver(std::move(manager).value());
    auto u32 = [&](size_t at) {
        return static_cast<uint32_t>(data[at]) | (static_cast<uint32_t>(data[at + 1]) << 8U) |
               (static_cast<uint32_t>(data[at + 2]) << 16U) |
               (static_cast<uint32_t>(data[at + 3]) << 24U);
    };
    for (size_t i = 2; i + 9 <= size; i += 9) {
        if (!driver.step(data[i], u32(i + 1), u32(i + 5)).ok()) {
            __builtin_trap();
        }
    }
    return 0;
}
