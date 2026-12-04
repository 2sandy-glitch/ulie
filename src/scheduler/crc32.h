// SPDX-License-Identifier: Apache-2.0
// scheduler/crc32.h: CRC-32 (IEEE 802.3, the zlib.crc32 polynomial) for the fake executor.
#pragma once

#include <cstdint>
#include <string_view>

namespace ulie::scheduler {

// zlib.crc32(data): reflected polynomial 0xEDB88320, init and final xor 0xFFFFFFFF.
// crc32("123456789") == 0xCBF43926.
uint32_t crc32(std::string_view data) noexcept;

}  // namespace ulie::scheduler
