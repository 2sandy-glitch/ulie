// SPDX-License-Identifier: Apache-2.0
// philox.cpp: Philox4x32-10 and the draw-key mapping (D29).

#include "sampler/philox.h"

#include <cstdint>

namespace ulie::sampler {

namespace {

// Round multipliers and Weyl key increments from the Philox paper (Random123 philox.h).
constexpr uint32_t kM0 = 0xD2511F53U;
constexpr uint32_t kM1 = 0xCD9E8D57U;
constexpr uint32_t kW0 = 0x9E3779B9U;  // golden ratio
constexpr uint32_t kW1 = 0xBB67AE85U;  // sqrt(3) - 1
constexpr int kRounds = 10;

constexpr uint32_t lo32(uint64_t v) noexcept {
    return static_cast<uint32_t>(v);
}

constexpr uint32_t hi32(uint64_t v) noexcept {
    return static_cast<uint32_t>(v >> 32U);
}

PhiloxCounter round(PhiloxCounter c, PhiloxKey k) noexcept {
    const uint64_t p0 = static_cast<uint64_t>(kM0) * c[0];
    const uint64_t p1 = static_cast<uint64_t>(kM1) * c[2];
    return {hi32(p1) ^ c[1] ^ k[0], lo32(p1), hi32(p0) ^ c[3] ^ k[1], lo32(p0)};
}

}  // namespace

PhiloxBlock philox4x32_10(PhiloxCounter counter, PhiloxKey key) noexcept {
    counter = round(counter, key);
    for (int r = 1; r < kRounds; ++r) {
        key[0] += kW0;
        key[1] += kW1;
        counter = round(counter, key);
    }
    return counter;
}

PhiloxBlock philox_block(const DrawKey& key) noexcept {
    return philox4x32_10(
        {lo32(key.position), hi32(key.position), lo32(key.stream), hi32(key.stream)},
        {lo32(key.seed), hi32(key.seed)});
}

double uniform_double(const DrawKey& key) noexcept {
    const PhiloxBlock b = philox_block(key);
    const uint64_t bits = (static_cast<uint64_t>(b[0]) << 32U) | b[1];
    constexpr double kTwoPowMinus53 = 1.0 / 9007199254740992.0;  // 2^-53
    return static_cast<double>(bits >> 11U) * kTwoPowMinus53;
}

}  // namespace ulie::sampler
