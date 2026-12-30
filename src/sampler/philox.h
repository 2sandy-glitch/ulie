// SPDX-License-Identifier: Apache-2.0
// sampler/philox.h: Philox4x32-10, the counter-based random number generator behind sampling (D29).
#pragma once

#include <array>
#include <cstdint>

// Philox4x32-10 as specified by Salmon, Moraes, Dror and Shaw, "Parallel random numbers: as easy as
// 1, 2, 3" (SC 2011), written here from the paper and the Random123 reference: a 128-bit counter
// and a 64-bit key go through 10 rounds of two 32x32->64 multiplies with a key bump (Weyl
// sequence) between rounds. It keeps no state: the same key and counter always give the same four
// words, on any compiler, CPU or GPU. Checked against the Random123 known-answer vectors in
// tests/unit/sampler/philox_test.cpp.

namespace ulie::sampler {

using PhiloxCounter = std::array<uint32_t, 4>;
using PhiloxKey = std::array<uint32_t, 2>;
using PhiloxBlock = std::array<uint32_t, 4>;

// Ten rounds of Philox4x32 on `counter` with `key`.
[[nodiscard]] PhiloxBlock philox4x32_10(PhiloxCounter counter, PhiloxKey key) noexcept;

// Which draw: the request's seed, the stream inside the request, and the position.
// - seed: the request's seed (or one drawn at random when the request has none).
// - stream: 0. Choice c of a request with n > 1 draws with seed + c instead (ST3), so a single
//   request can repeat it. Never the server's request id, so the same seed gives the same text in
//   a new request.
// - position: the position of the token being sampled in its sequence.
// Nothing else goes in, so a draw never depends on batch make-up, batch order or step count (D29).
struct DrawKey {
    uint64_t seed = 0;
    uint64_t stream = 0;
    uint64_t position = 0;
};

// The Philox block of one draw: key = seed (low word first), counter = {position low, position
// high, stream low, stream high}.
[[nodiscard]] PhiloxBlock philox_block(const DrawKey& key) noexcept;

// A uniform double in [0, 1) with 53 random bits, from the first two words of philox_block(key):
// ((word0 << 32 | word1) >> 11) * 2^-53. Words 2 and 3 are left for later uses.
[[nodiscard]] double uniform_double(const DrawKey& key) noexcept;

}  // namespace ulie::sampler
