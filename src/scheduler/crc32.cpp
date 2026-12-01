// SPDX-License-Identifier: Apache-2.0
// crc32.cpp: table-driven CRC-32 (IEEE 802.3), the same function as zlib.crc32.

#include "scheduler/crc32.h"

#include <array>

namespace ulie::scheduler {
namespace {

constexpr uint32_t kPolynomial = 0xEDB88320U;  // reflected 0x04C11DB7

constexpr std::array<uint32_t, 256> make_table() {
    std::array<uint32_t, 256> table{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1U) != 0 ? kPolynomial ^ (c >> 1U) : c >> 1U;
        }
        table[i] = c;
    }
    return table;
}

constexpr std::array<uint32_t, 256> kTable = make_table();

}  // namespace

uint32_t crc32(std::string_view data) noexcept {
    uint32_t c = 0xFFFFFFFFU;
    for (const char ch : data) {
        c = kTable[(c ^ static_cast<uint8_t>(ch)) & 0xFFU] ^ (c >> 8U);
    }
    return c ^ 0xFFFFFFFFU;
}

}  // namespace ulie::scheduler
