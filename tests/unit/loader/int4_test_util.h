// SPDX-License-Identifier: Apache-2.0
// int4_test_util.h: writes small GPTQ and AWQ INT4 tensors from plain codes, scales and zero
// points, for the loader tests (T46).
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "loader_test_util.h"
#include "ulie/dtype.h"

namespace ulie::models::testing {

using ulie::loader::testing::Bytes;

struct StTensor {
    std::string name;
    std::string dtype;  // safetensors spelling
    std::vector<int64_t> shape;
    Bytes data;
};

template <class T>
Bytes le_bytes(const std::vector<T>& values) {
    Bytes out;
    for (const T v : values) {
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            out.push_back(static_cast<std::byte>((static_cast<uint64_t>(v) >> (8 * i)) & 0xFFU));
        }
    }
    return out;
}

inline StTensor i32(std::string name, std::vector<int64_t> shape, const std::vector<uint32_t>& v) {
    return {std::move(name), "I32", std::move(shape), le_bytes(v)};
}

inline StTensor f16(std::string name, std::vector<int64_t> shape, const std::vector<float>& v) {
    std::vector<uint16_t> bits;
    bits.reserve(v.size());
    for (const float x : v) {
        bits.push_back(ulie::f32_to_f16_bits(x));
    }
    return {std::move(name), "F16", std::move(shape), le_bytes(bits)};
}

inline StTensor f32(std::string name, std::vector<int64_t> shape, const std::vector<float>& v) {
    std::vector<uint32_t> bits;
    bits.reserve(v.size());
    for (const float x : v) {
        bits.push_back(std::bit_cast<uint32_t>(x));
    }
    return {std::move(name), "F32", std::move(shape), le_bytes(bits)};
}

inline void write_st(const std::filesystem::path& path, const std::vector<StTensor>& tensors) {
    std::string header = "{";
    Bytes data;
    for (const StTensor& t : tensors) {
        header += (header.size() > 1 ? ",\"" : "\"") + t.name + "\":{\"dtype\":\"" + t.dtype +
                  "\",\"shape\":[";
        for (std::size_t i = 0; i < t.shape.size(); ++i) {
            header += (i != 0 ? "," : "") + std::to_string(t.shape[i]);
        }
        header += "],\"data_offsets\":[" + std::to_string(data.size()) + "," +
                  std::to_string(data.size() + t.data.size()) + "]}";
        data.insert(data.end(), t.data.begin(), t.data.end());
    }
    header += "}";
    ulie::loader::testing::write_file(path, ulie::loader::testing::st_file(header, data));
}

// One weight in plain form: a value per entry, [out, in] and [out, group].
struct PlainInt4 {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t group_size = 0;
    std::vector<uint32_t> codes{};
    std::vector<uint32_t> zeros{};
    std::vector<float> scales{};
    std::vector<uint32_t> group_of{};  // per column

    [[nodiscard]] std::size_t groups() const { return (cols + group_size - 1) / group_size; }

    // The FP32 weight by the formula of both formats.
    [[nodiscard]] std::vector<float> weight() const {
        std::vector<float> w;
        w.reserve(rows * cols);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                const std::size_t g = (r * groups()) + group_of[c];
                w.push_back(scales[g] * (static_cast<float>(codes[(r * cols) + c]) -
                                         static_cast<float>(zeros[g])));
            }
        }
        return w;
    }
};

// Random codes, scales that FP16 holds exactly, zero points from `zero_low` to 15. With
// `act_order` the columns are dealt to the groups at random, as GPTQ does with desc_act.
inline PlainInt4 random_int4(std::size_t rows, std::size_t cols, std::size_t group_size,
                             uint32_t seed, uint32_t zero_low, bool act_order) {
    std::mt19937 engine(seed);
    const auto rng = [&engine] {
        return static_cast<uint32_t>(engine());
    };
    PlainInt4 p{.rows = rows, .cols = cols, .group_size = group_size};
    for (std::size_t i = 0; i < rows * cols; ++i) {
        p.codes.push_back(rng() % 16U);
    }
    for (std::size_t i = 0; i < rows * p.groups(); ++i) {
        p.zeros.push_back(zero_low + (rng() % (16U - zero_low)));
        p.scales.push_back(static_cast<float>(1U + (rng() % 1024U)) / 4096.0F);
    }
    for (std::size_t c = 0; c < cols; ++c) {
        p.group_of.push_back(static_cast<uint32_t>(c / group_size));
    }
    if (act_order) {
        for (std::size_t c = cols; c > 1; --c) {
            std::swap(p.group_of[c - 1], p.group_of[rng() % c]);
        }
    }
    return p;
}

// GPTQ: codes along the input columns, eight per word; zero points along the outputs, minus
// `zero_offset` (1 for v1, 0 for v2).
inline std::vector<StTensor> gptq_tensors(const std::string& module, const PlainInt4& p,
                                          uint32_t zero_offset) {
    const std::size_t groups = p.groups();
    std::vector<uint32_t> qweight(p.cols / 8 * p.rows, 0U);
    std::vector<uint32_t> qzeros(groups * (p.rows / 8), 0U);
    std::vector<float> scales(groups * p.rows);
    for (std::size_t r = 0; r < p.rows; ++r) {
        for (std::size_t c = 0; c < p.cols; ++c) {
            qweight[((c / 8) * p.rows) + r] |= p.codes[(r * p.cols) + c] << (4 * (c % 8));
        }
        for (std::size_t g = 0; g < groups; ++g) {
            const uint32_t stored = (p.zeros[(r * groups) + g] - zero_offset) & 0xFU;
            qzeros[(g * (p.rows / 8)) + (r / 8)] |= stored << (4 * (r % 8));
            scales[(g * p.rows) + r] = p.scales[(r * groups) + g];
        }
    }
    const auto rows = static_cast<int64_t>(p.rows);
    const auto cols = static_cast<int64_t>(p.cols);
    const auto g = static_cast<int64_t>(groups);
    return {i32(module + ".qweight", {cols / 8, rows}, qweight),
            i32(module + ".qzeros", {g, rows / 8}, qzeros),
            f16(module + ".scales", {g, rows}, scales), i32(module + ".g_idx", {cols}, p.group_of)};
}

// AWQ GEMM: codes and zero points along the outputs; the eight outputs of a word sit at the
// nibbles 0, 4, 1, 5, 2, 6, 3, 7.
inline std::vector<StTensor> awq_tensors(const std::string& module, const PlainInt4& p) {
    constexpr std::array<uint32_t, 8> kNibble = {0, 4, 1, 5, 2, 6, 3, 7};
    const std::size_t groups = p.groups();
    const std::size_t words = p.rows / 8;
    std::vector<uint32_t> qweight(p.cols * words, 0U);
    std::vector<uint32_t> qzeros(groups * words, 0U);
    std::vector<float> scales(groups * p.rows);
    for (std::size_t r = 0; r < p.rows; ++r) {
        const uint32_t shift = 4 * kNibble.at(r % 8);
        for (std::size_t c = 0; c < p.cols; ++c) {
            qweight[(c * words) + (r / 8)] |= p.codes[(r * p.cols) + c] << shift;
        }
        for (std::size_t g = 0; g < groups; ++g) {
            qzeros[(g * words) + (r / 8)] |= p.zeros[(r * groups) + g] << shift;
            scales[(g * p.rows) + r] = p.scales[(r * groups) + g];
        }
    }
    const auto rows = static_cast<int64_t>(p.rows);
    const auto cols = static_cast<int64_t>(p.cols);
    const auto g = static_cast<int64_t>(groups);
    return {i32(module + ".qweight", {cols, rows / 8}, qweight),
            i32(module + ".qzeros", {g, rows / 8}, qzeros),
            f16(module + ".scales", {g, rows}, scales)};
}

}  // namespace ulie::models::testing
