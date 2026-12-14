// SPDX-License-Identifier: Apache-2.0
// siphash.cpp: SipHash-2-4 (see siphash.h for the reference).

#include "kv_cache/hashing/siphash.h"

#include <bit>

namespace ulie::kv {
namespace {

// Little-endian load of up to 8 bytes, byte by byte, so the host byte order never matters.
uint64_t load_le(std::span<const std::byte> bytes) noexcept {
    uint64_t v = 0;
    for (size_t i = 0; i < bytes.size(); ++i) {
        v |= static_cast<uint64_t>(std::to_integer<uint8_t>(bytes[i])) << (8 * i);
    }
    return v;
}

struct SipState {
    uint64_t v0;
    uint64_t v1;
    uint64_t v2;
    uint64_t v3;

    void round() noexcept {
        v0 += v1;
        v1 = std::rotl(v1, 13);
        v1 ^= v0;
        v0 = std::rotl(v0, 32);
        v2 += v3;
        v3 = std::rotl(v3, 16);
        v3 ^= v2;
        v0 += v3;
        v3 = std::rotl(v3, 21);
        v3 ^= v0;
        v2 += v1;
        v1 = std::rotl(v1, 17);
        v1 ^= v2;
        v2 = std::rotl(v2, 32);
    }

    void compress(uint64_t m) noexcept {
        v3 ^= m;
        round();
        round();
        v0 ^= m;
    }
};

}  // namespace

uint64_t siphash24(SipKey key, std::span<const std::byte> message) noexcept {
    // Initial constants: "somepseudorandomlygeneratedbytes" (paper, section 2).
    SipState s{.v0 = key.k0 ^ 0x736f6d6570736575ULL,
               .v1 = key.k1 ^ 0x646f72616e646f6dULL,
               .v2 = key.k0 ^ 0x6c7967656e657261ULL,
               .v3 = key.k1 ^ 0x7465646279746573ULL};
    const size_t full = message.size() / 8 * 8;
    for (size_t i = 0; i < full; i += 8) {
        s.compress(load_le(message.subspan(i, 8)));
    }
    // Last word: the remaining 0-7 bytes, with the message length mod 256 in the top byte.
    const uint64_t last =
        load_le(message.subspan(full)) | (static_cast<uint64_t>(message.size() & 0xffU) << 56);
    s.compress(last);
    s.v2 ^= 0xffU;
    for (int i = 0; i < 4; ++i) {
        s.round();
    }
    return s.v0 ^ s.v1 ^ s.v2 ^ s.v3;
}

}  // namespace ulie::kv
