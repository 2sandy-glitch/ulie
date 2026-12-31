// SPDX-License-Identifier: Apache-2.0
// gguf_fuzz.cpp: libFuzzer target for the GGUF parser (T41, whole file bytes in memory).

#include <cstddef>
#include <cstdint>
#include <span>

#include "gguf/gguf_parser.h"
#include "ulie/gguf.h"

// Any input must give OK or an error Status; ASan/UBSan turn any memory or arithmetic bug into a
// crash. For accepted files the promises of the parser are checked too: every tensor lies inside
// the input, after the header, on the alignment, with whole blocks of a known type, and its shape
// has no outer dim of 1 (unless that is its only dim).
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    const std::span<const std::byte> file(reinterpret_cast<const std::byte*>(data), size);
    const auto h = ulie::loader::detail::parse_gguf(file);
    if (!h.ok()) {
        return 0;
    }
    if (h->data_offset > size || h->alignment == 0 || h->data_offset % h->alignment != 0) {
        __builtin_trap();
    }
    for (const auto& t : h->tensors) {
        const auto block = ulie::loader::ggml_block(static_cast<uint32_t>(t.type));
        if (t.offset < h->data_offset || t.offset > size || t.nbytes > size - t.offset ||
            (t.offset - h->data_offset) % h->alignment != 0 || block.elements == 0 ||
            t.nbytes % block.bytes != 0 || t.shape.empty() || t.shape.size() > 4 ||
            (t.shape.size() > 1 && t.shape[0] == 1)) {
            __builtin_trap();
        }
    }
    return 0;
}
