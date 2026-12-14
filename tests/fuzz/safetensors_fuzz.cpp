// SPDX-License-Identifier: Apache-2.0
// safetensors_fuzz.cpp: libFuzzer target for the safetensors parser (whole file bytes in memory).

#include <cstddef>
#include <cstdint>
#include <span>

#include "safetensors/safetensors_parser.h"

// Any input must give OK or an error Status; ASan/UBSan turn any memory or arithmetic bug into a
// crash. For accepted files, every tensor range must lie inside the input.
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    const std::span<const std::byte> file(reinterpret_cast<const std::byte*>(data), size);
    const auto header = ulie::loader::detail::parse_safetensors(file);
    if (header.ok()) {
        for (const auto& t : header->tensors) {
            if (t.offset > size || t.nbytes > size - t.offset) {
                __builtin_trap();
            }
        }
    }
    return 0;
}
