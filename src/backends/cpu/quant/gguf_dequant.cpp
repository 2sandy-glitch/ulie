// SPDX-License-Identifier: Apache-2.0
// gguf_dequant.cpp: scalar dequantisation of ggml blocks (T42: F32, F16, BF16, Q8_0; T43: Q4_K,
// Q5_K, Q6_K). Source bytes may be unaligned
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
constexpr uint32_t kQ4_K = 12;
constexpr uint32_t kQ5_K = 13;
constexpr uint32_t kQ6_K = 14;
constexpr uint32_t kBF16 = 30;

constexpr uint32_t kQ8_0Elements = 32;
constexpr uint32_t kQ8_0Bytes = 2 + kQ8_0Elements;  // f16 d, int8 q[32]

// K-quants: super-blocks of 256 values in sub-blocks with their own 6-bit (Q4_K, Q5_K) or 8-bit
// (Q6_K) scales. Layouts from ggml-common.h.
constexpr uint32_t kQK = 256;
constexpr uint32_t kQ4_KBytes = 2 + 2 + 12 + 128;       // f16 d, f16 dmin, scales[12], qs[128]
constexpr uint32_t kQ5_KBytes = 2 + 2 + 12 + 32 + 128;  // ... qh[32] (5th bits), qs[128]
constexpr uint32_t kQ6_KBytes = 128 + 64 + 16 + 2;      // ql[128], qh[64], int8 scales[16], f16 d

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

// Scale and min of sub-block j (0..7) from the 12 packed bytes of a Q4_K / Q5_K block: 6 bits
// each; sub-blocks 4..7 keep their top 2 bits in the top of bytes 0..7 (ggml get_scale_min_k4).
void scale_min_k4(int j, const std::byte* q, uint8_t* sc, uint8_t* m) {
    const auto b = [q](int i) {
        return static_cast<uint8_t>(q[i]);
    };
    if (j < 4) {
        *sc = b(j) & 63U;
        *m = b(j + 4) & 63U;
    } else {
        *sc = static_cast<uint8_t>((b(j + 4) & 0xFU) |
                                   ((static_cast<uint32_t>(b(j - 4)) >> 6U) << 4U));
        *m = static_cast<uint8_t>((b(j + 4) >> 4U) | ((b(j) >> 6U) << 4U));
    }
}

// value = (d * sc) * q - (dmin * m), each product rounded to float32 on its own (no fused
// multiply-add), as the reference does.
float affine(float scale, float q, float min) {
    const float scaled = scale * q;
    return scaled - min;
}

void dequant_q4_k(const std::byte* src, float* out, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const std::byte* block = src + (b * kQ4_KBytes);
        const float d = f16_bits_to_f32(load_u16(block));
        const float dmin = f16_bits_to_f32(load_u16(block + 2));
        const std::byte* scales = block + 4;
        const std::byte* q = block + 16;
        float* y = out + (b * kQK);
        for (int j = 0; j < 8; j += 2) {  // 64 values per step: low nibbles, then high nibbles
            uint8_t sc = 0;
            uint8_t m = 0;
            scale_min_k4(j, scales, &sc, &m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = dmin * static_cast<float>(m);
            scale_min_k4(j + 1, scales, &sc, &m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = dmin * static_cast<float>(m);
            for (int l = 0; l < 32; ++l) {
                const auto v = static_cast<uint8_t>(q[l]);
                y[l] = affine(d1, static_cast<float>(v & 0xFU), m1);
                y[l + 32] = affine(d2, static_cast<float>(v >> 4U), m2);
            }
            y += 64;
            q += 32;
        }
    }
}

void dequant_q5_k(const std::byte* src, float* out, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const std::byte* block = src + (b * kQ5_KBytes);
        const float d = f16_bits_to_f32(load_u16(block));
        const float dmin = f16_bits_to_f32(load_u16(block + 2));
        const std::byte* scales = block + 4;
        const std::byte* qh = block + 16;
        const std::byte* ql = block + 48;
        float* y = out + (b * kQK);
        unsigned u1 = 1;
        unsigned u2 = 2;
        for (int j = 0; j < 8; j += 2) {
            uint8_t sc = 0;
            uint8_t m = 0;
            scale_min_k4(j, scales, &sc, &m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = dmin * static_cast<float>(m);
            scale_min_k4(j + 1, scales, &sc, &m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = dmin * static_cast<float>(m);
            for (int l = 0; l < 32; ++l) {
                const auto lo = static_cast<uint8_t>(ql[l]);
                const auto hi = static_cast<uint8_t>(qh[l]);
                const unsigned q1 = (lo & 0xFU) + ((hi & u1) != 0 ? 16U : 0U);
                const unsigned q2 = (lo >> 4U) + ((hi & u2) != 0 ? 16U : 0U);
                y[l] = affine(d1, static_cast<float>(q1), m1);
                y[l + 32] = affine(d2, static_cast<float>(q2), m2);
            }
            y += 64;
            ql += 32;
            u1 <<= 2U;
            u2 <<= 2U;
        }
    }
}

void dequant_q6_k(const std::byte* src, float* out, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const std::byte* block = src + (b * kQ6_KBytes);
        const std::byte* ql = block;
        const std::byte* qh = block + 128;
        const std::byte* sc = block + 192;
        const float d = f16_bits_to_f32(load_u16(block + 208));
        float* y = out + (b * kQK);
        for (int half = 0; half < 2; ++half) {  // 128 values per half
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const auto h = static_cast<unsigned>(static_cast<uint8_t>(qh[l]));
                const auto a = static_cast<unsigned>(static_cast<uint8_t>(ql[l]));
                const auto c = static_cast<unsigned>(static_cast<uint8_t>(ql[l + 32]));
                const int q1 = static_cast<int>((a & 0xFU) | (((h >> 0U) & 3U) << 4U)) - 32;
                const int q2 = static_cast<int>((c & 0xFU) | (((h >> 2U) & 3U) << 4U)) - 32;
                const int q3 = static_cast<int>((a >> 4U) | (((h >> 4U) & 3U) << 4U)) - 32;
                const int q4 = static_cast<int>((c >> 4U) | (((h >> 6U) & 3U) << 4U)) - 32;
                const auto s = [sc](int i) {
                    return static_cast<float>(static_cast<int8_t>(sc[i]));
                };
                // (d * scale) * q, each product rounded on its own.
                const float s1 = d * s(is + 0);
                const float s2 = d * s(is + 2);
                const float s3 = d * s(is + 4);
                const float s4 = d * s(is + 6);
                y[l] = s1 * static_cast<float>(q1);
                y[l + 32] = s2 * static_cast<float>(q2);
                y[l + 64] = s3 * static_cast<float>(q3);
                y[l + 96] = s4 * static_cast<float>(q4);
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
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
        case kQ4_K:
            return {.elements = kQK, .bytes = kQ4_KBytes};
        case kQ5_K:
            return {.elements = kQK, .bytes = kQ5_KBytes};
        case kQ6_K:
            return {.elements = kQK, .bytes = kQ6_KBytes};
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
        case kQ8_0:
            dequant_q8_0(src.data(), out.data(), n_blocks);
            break;
        case kQ4_K:
            dequant_q4_k(src.data(), out.data(), n_blocks);
            break;
        case kQ5_K:
            dequant_q5_k(src.data(), out.data(), n_blocks);
            break;
        default:
            dequant_q6_k(src.data(), out.data(), n_blocks);
            break;
    }
    return {};
}

}  // namespace ulie::cpu
