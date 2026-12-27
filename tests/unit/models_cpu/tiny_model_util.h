// SPDX-License-Identifier: Apache-2.0
// tiny_model_util.h: writes tiny random Llama-layout checkpoints (safetensors + config.json) for
// the CPU forward tests.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "loader_test_util.h"
#include "ulie/dtype.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"

namespace ulie::models::cpu::testing {

using ulie::DType;
using ulie::loader::testing::Bytes;
using ulie::loader::testing::st_file;
using ulie::loader::testing::write_file;

// Values exactly representable in BF16 and F16 (small multiples of 1/64), so every dtype widens to
// the same floats.
inline std::vector<float> values(std::size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-128, 128);
    std::vector<float> out(n);
    for (float& v : out) {
        v = static_cast<float>(dist(rng)) / 64.0F;
    }
    return out;
}

inline void append(Bytes& data, const std::vector<float>& v, DType dtype) {
    for (const float f : v) {
        if (dtype == DType::kF32) {
            std::array<std::byte, 4> b{};
            std::memcpy(b.data(), &f, 4);
            data.insert(data.end(), b.begin(), b.end());
        } else {
            const uint16_t h =
                dtype == DType::kBF16 ? ulie::f32_to_bf16_bits(f) : ulie::f32_to_f16_bits(f);
            data.push_back(static_cast<std::byte>(h & 0xFFU));
            data.push_back(static_cast<std::byte>(h >> 8U));
        }
    }
}

// Writes a safetensors file holding every expected weight of `config`, cycling F32, BF16 and F16,
// and returns the floats written per name.
inline std::vector<std::pair<std::string, std::vector<float>>> write_model(
    const ModelConfig& config, const std::filesystem::path& p, bool with_lm_head,
    float qk_scale = 1.0F) {
    std::vector<std::pair<std::string, std::vector<float>>> written;
    std::string header = "{";
    Bytes data;
    uint32_t seed = 1;
    const std::array<DType, 3> dtypes = {DType::kF32, DType::kBF16, DType::kF16};
    for (const auto& t : ulie::models::expected_weights(config)) {
        if (t.name == "lm_head.weight" && !with_lm_head) {
            continue;
        }
        std::size_t n = 1;
        for (const int64_t d : t.shape) {
            n *= static_cast<std::size_t>(d);
        }
        const DType dtype = dtypes.at(seed % 3);
        std::vector<float> v = values(n, seed++);
        // Random queries and keys give attention scores far from 0, so softmax acts like arg-max.
        if (t.name.find("q_proj") != std::string::npos ||
            t.name.find("k_proj") != std::string::npos) {
            for (float& x : v) {
                x *= qk_scale;
            }
        }
        const std::size_t begin = data.size();
        append(data, v, dtype);
        if (header.size() > 1) {
            header += ",";
        }
        header += "\"" + t.name + "\":{\"dtype\":\"" +
                  (dtype == DType::kF32 ? "F32" : (dtype == DType::kBF16 ? "BF16" : "F16")) +
                  "\",\"shape\":[";
        for (std::size_t i = 0; i < t.shape.size(); ++i) {
            header += (i != 0 ? "," : "") + std::to_string(t.shape[i]);
        }
        header += "],\"data_offsets\":[" + std::to_string(begin) + "," +
                  std::to_string(data.size()) + "]}";
        written.emplace_back(t.name, std::move(v));
    }
    header += "}";
    while (header.size() % 8 != 0) {
        header += ' ';
    }
    write_file(p, st_file(header, data));
    return written;
}

}  // namespace ulie::models::cpu::testing
