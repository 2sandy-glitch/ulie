// SPDX-License-Identifier: Apache-2.0
// sha256.h: Sha256, a small streaming SHA-256 (FIPS 180-4) for model file integrity checks.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace ulie::loader::detail {

// Streaming SHA-256. Used only to compare files against published digests (ADR-0020 decision 7);
// it is not a general crypto library and has no secret inputs, so constant-time code is not
// needed. Checked against the FIPS 180-4 example vectors in tests/unit/loader/integrity_test.cpp.
class Sha256 {
public:
    using Digest = std::array<uint8_t, 32>;

    Sha256() noexcept;

    void update(std::span<const std::byte> data) noexcept;

    // The digest of everything passed to update(). The object must not be used afterwards.
    [[nodiscard]] Digest finish() noexcept;

    // 64 lower-case hex digits.
    [[nodiscard]] static std::string to_hex(const Digest& digest);

private:
    void compress(const uint8_t* block) noexcept;

    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, 64> block_{};
    size_t block_used_ = 0;
    uint64_t total_bytes_ = 0;
};

}  // namespace ulie::loader::detail
