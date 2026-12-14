// SPDX-License-Identifier: Apache-2.0
// gguf_dequant.cpp: scalar dequantisation of ggml blocks (T42). Source bytes may be unaligned
// (they come straight from a mapped GGUF file), so every multi-byte read goes through memcpy.

#include "backends/cpu/quant/gguf_dequant.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>

#include "ulie/dtype.h"
#include "ulie/status.h"

namespace ulie::cpu {

namespace {

constexpr uint32_t kF32 = 0;
constexpr uint32_t kF16 = 1;
constexpr uint32_t kQ8_0 = 8;
constexpr uint32_t kBF16 = 30;

constexpr uint32_t kQ8_0Elements = 32;
constexpr uint32_t kQ8_0Bytes = 2 + kQ8_0Elements;  // f16 d, int8 q[32]

uint16_t load_u16(const std::byte* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

void dequant_f32(const std::byte* src, float* out, size_t n) {
    std::memcpy(out, src, n * sizeof(float));
}

void dequant_f16(const std::byte* src, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = f16_bits_to_f32(load_u16(src + (2 * i)));
    }
}

void dequant_bf16(const std::byte* src, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = bf16_bits_to_f32(load_u16(src + (2 * i)));
    }
}

void dequant_q8_0(const std::byte* src, float* out, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const std::byte* block = src + (b * kQ8_0Bytes);
        const float d = f16_bits_to_f32(load_u16(block));
        float* y = out + (b * kQ8_0Elements);
        for (uint32_t i = 0; i < kQ8_0Elements; ++i) {
            const auto q = static_cast<int8_t>(block[2 + i]);
            y[i] = static_cast<float>(q) * d;
        }
    }
}

}  // namespace

QuantBlock dequant_block(uint32_t ggml_type) noexcept {
    switch (ggml_type) {
        case kF32:
            return {.elements = 1, .bytes = 4};
        case kF16:
        case kBF16:
            return {.elements = 1, .bytes = 2};
        case kQ8_0:
            return {.elements = kQ8_0Elements, .bytes = kQ8_0Bytes};
        default:
            return {};
    }
}

Status dequantize(uint32_t ggml_type, std::span<const std::byte> src, std::span<float> out) {
    const QuantBlock block = dequant_block(ggml_type);
    if (block.elements == 0) {
        return Status::unsupported("dequantize: ggml type " + std::to_string(ggml_type) +
                                   " has no CPU dequantisation");
    }
    if (out.size() % block.elements != 0) {
        return Status::invalid_argument("dequantize: " + std::to_string(out.size()) +
                                        " values are not whole blocks of " +
                                        std::to_string(block.elements));
    }
    const size_t n_blocks = out.size() / block.elements;
    if (src.size() / block.bytes != n_blocks || src.size() % block.bytes != 0) {
        return Status::invalid_argument("dequantize: " + std::to_string(src.size()) +
                                        " bytes for " + std::to_string(n_blocks) + " blocks of " +
                                        std::to_string(block.bytes));
    }
    if (out.empty()) {
        return {};
    }
    switch (ggml_type) {
        case kF32:
            dequant_f32(src.data(), out.data(), out.size());
            break;
        case kF16:
            dequant_f16(src.data(), out.data(), out.size());
            break;
        case kBF16:
            dequant_bf16(src.data(), out.data(), out.size());
            break;
        default:
            dequant_q8_0(src.data(), out.data(), n_blocks);
            break;
    }
    return {};
}

}  // namespace ulie::cpu
