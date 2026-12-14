// SPDX-License-Identifier: Apache-2.0
// gguf_parser.h: parse_gguf, the strict, I/O-free check of a whole GGUF file (T41).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "ulie/gguf.h"
#include "ulie/status.h"

namespace ulie::loader::detail {

// ADR-0020 caps for GGUF.
inline constexpr uint64_t kGgufMaxHeaderBytes = 100ULL * 1024 * 1024;  // before the data section
inline constexpr uint64_t kGgufMaxTensors = uint64_t{1} << 20U;
inline constexpr uint64_t kGgufMaxKeys = uint64_t{1} << 20U;
inline constexpr uint64_t kGgufMaxKeyBytes = 65535;
inline constexpr uint64_t kGgufMaxStringBytes = uint64_t{16} << 20U;  // 16 MiB
inline constexpr uint64_t kGgufMaxArrayItems = uint64_t{1} << 24U;
inline constexpr uint64_t kGgufMaxNameBytes = 63;  // ggml GGML_MAX_NAME is 64 with the NUL
inline constexpr uint32_t kGgufMaxDims = 4;
inline constexpr uint64_t kGgufDefaultAlignment = 32;

struct GgufHeader {
    uint32_t version = 0;
    uint64_t alignment = kGgufDefaultAlignment;
    uint64_t data_offset = 0;  // first byte of the data section
    std::vector<GgufMetadata> metadata;
    std::vector<GgufTensorInfo> tensors;  // file order; offsets absolute
};

// Checks `file` (the header, metadata, tensor index and data section) against GGUF v2/v3 and the
// caps in ulie/gguf.h. Errors are kParseError (malformed, truncated, duplicates), kOutOfRange
// (caps, overflow, bad offsets) or kUnsupported (version, unknown type id or value type). Messages
// name the key or tensor; the caller adds the file name. Never reads outside `file`.
Result<GgufHeader> parse_gguf(std::span<const std::byte> file);

}  // namespace ulie::loader::detail
