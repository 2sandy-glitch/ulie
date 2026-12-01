// SPDX-License-Identifier: Apache-2.0
// safetensors_parser.h: parse_safetensors, the strict, I/O-free check of a whole safetensors file.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "ulie/loader.h"
#include "ulie/status.h"

namespace ulie::loader::detail {

// ADR-0020 caps.
inline constexpr uint64_t kMaxHeaderBytes = 100ULL * 1024 * 1024;  // 100 MB
inline constexpr size_t kMaxTensorCount = size_t{1} << 20;         // per file

struct SafetensorsHeader {
    std::vector<TensorInfo> tensors;  // sorted by name; offsets absolute; file_index 0
    std::map<std::string, std::string> metadata;
    uint64_t header_bytes = 0;  // N, the JSON length; data starts at 8 + N
};

// Checks `file` (all of it: the 8-byte length, the JSON header and the data section) against the
// safetensors format and the rules in NFR-S03:
// - 8-byte little-endian header length N, N in [1, 100 MB], 8 + N <= file size;
// - the header is UTF-8 JSON, starts with '{', may end with spaces; an object whose keys are tensor
//   names plus an optional "__metadata__" object of string values;
// - each tensor has exactly dtype (allow-list F32, F16, BF16, I32, I8), shape (rank <= 8,
//   non-negative integer dims) and data_offsets [begin, end] (non-negative integers);
// - no duplicate names or fields; at most kMaxTensorCount tensors;
// - product(shape) * dtype size is computed with overflow checks and equals end - begin;
// - the tensors cover the data section exactly: no overlaps, no holes, no trailing bytes.
// Errors are kParseError (malformed), kOutOfRange (sizes, caps, offsets past the end) or
// kUnsupported (known dtype ULIE does not load; big-endian host). Messages name the tensor; the
// caller adds the file name. Never reads outside `file`.
Result<SafetensorsHeader> parse_safetensors(std::span<const std::byte> file);

}  // namespace ulie::loader::detail
