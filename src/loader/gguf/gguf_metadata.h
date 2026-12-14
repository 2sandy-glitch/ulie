// SPDX-License-Identifier: Apache-2.0
// gguf_metadata.h: read_gguf_metadata, the strict reader of the GGUF key-value section (T41).
#pragma once

#include <cstdint>

#include "gguf/gguf_cursor.h"
#include "gguf/gguf_parser.h"
#include "ulie/status.h"

namespace ulie::loader::detail {

// Reads `count` key-value pairs at the cursor into h.metadata, in file order. Keys are printable
// ASCII, unique and at most kGgufMaxKeyBytes long; strings and arrays keep to their caps; nested
// arrays and unknown value types are kUnsupported; a bool is 0 or 1. general.alignment, when
// present, must be a u32 power of two up to 1 MiB and is stored in h.alignment.
Status read_gguf_metadata(Cursor& c, uint64_t count, GgufHeader& h);

}  // namespace ulie::loader::detail
