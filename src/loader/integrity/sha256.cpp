// SPDX-License-Identifier: Apache-2.0
// sha256.cpp: SHA-256 compression function and padding, written from FIPS 180-4 sections 4-6.

#include "integrity/sha256.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace ulie::loader::detail {

namespace {

// FIPS 180-4 section 4.2.2: the first 32 bits of the fractional parts of the cube roots of the
// first 64 primes.
constexpr std::array<uint32_t, 64> kRound = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

// Section 5.3.3: the initial hash value.
constexpr std::array<uint32_t, 8> kInitial = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                              0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};

constexpr size_t kBlockBytes = 64;

}  // namespace

Sha256::Sha256() noexcept : state_(kInitial) {
}

void Sha256::compress(const uint8_t* block) noexcept {
    std::array<uint32_t, 64> w{};
    for (size_t t = 0; t < 16; ++t) {  // big-endian words
        const uint8_t* word = block + (4 * t);
        w[t] = (uint32_t{word[0]} << 24) | (uint32_t{word[1]} << 16) | (uint32_t{word[2]} << 8) |
               uint32_t{word[3]};
    }
    for (size_t t = 16; t < 64; ++t) {
        const uint32_t s0 = std::rotr(w[t - 15], 7) ^ std::rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
        const uint32_t s1 = std::rotr(w[t - 2], 17) ^ std::rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
        w[t] = w[t - 16] + s0 + w[t - 7] + s1;
    }
    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];
    for (size_t t = 0; t < 64; ++t) {
        const uint32_t big_s1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + big_s1 + ch + kRound[t] + w[t];
        const uint32_t big_s0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = big_s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256::update(std::span<const std::byte> data) noexcept {
    total_bytes_ += data.size();
    const auto* p = reinterpret_cast<const uint8_t*>(data.data());
    size_t left = data.size();
    if (block_used_ > 0) {
        const size_t take = std::min(left, kBlockBytes - block_used_);
        std::copy_n(p, take, block_.begin() + static_cast<std::ptrdiff_t>(block_used_));
        block_used_ += take;
        p += take;
        left -= take;
        if (block_used_ < kBlockBytes) {
            return;
        }
        compress(block_.data());
        block_used_ = 0;
    }
    while (left >= kBlockBytes) {  // whole blocks straight from the input, no copy
        compress(p);
        p += kBlockBytes;
        left -= kBlockBytes;
    }
    std::copy_n(p, left, block_.begin());
    block_used_ = left;
}

Sha256::Digest Sha256::finish() noexcept {
    // Section 5.1.1: append 0x80, zeros to 56 mod 64, then the bit length as a big-endian u64.
    const uint64_t bit_length = total_bytes_ * 8;
    block_[block_used_++] = 0x80;
    if (block_used_ > kBlockBytes - 8) {
        std::fill(block_.begin() + static_cast<std::ptrdiff_t>(block_used_), block_.end(), 0);
        compress(block_.data());
        block_used_ = 0;
    }
    std::fill(block_.begin() + static_cast<std::ptrdiff_t>(block_used_), block_.end() - 8, 0);
    for (size_t i = 0; i < 8; ++i) {
        block_[kBlockBytes - 1 - i] = static_cast<uint8_t>(bit_length >> (8 * i));
    }
    compress(block_.data());
    Digest out{};
    for (size_t i = 0; i < 8; ++i) {
        for (size_t b = 0; b < 4; ++b) {  // big-endian
            out[(4 * i) + b] = static_cast<uint8_t>(state_[i] >> (24 - (8 * b)));
        }
    }
    return out;
}

std::string Sha256::to_hex(const Digest& digest) {
    constexpr std::string_view kHex = "0123456789abcdef";
    std::string out;
    out.reserve(2 * digest.size());
    for (const uint8_t byte : digest) {
        out += kHex[byte >> 4];
        out += kHex[byte & 0x0F];
    }
    return out;
}

}  // namespace ulie::loader::detail
