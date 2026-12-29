// SPDX-License-Identifier: Apache-2.0
// int4_config.h: Int4Config, the quantization_config of a GPTQ or AWQ INT4 checkpoint.
// Free of JSON types, so that every user of the models may include it.
#pragma once

#include <cstdint>
#include <string_view>

namespace ulie::models {

// How the file packs codes and zero points. The layouts are described in
// docs/design/modules/models.md, "INT4 checkpoints".
enum class Int4Format : uint8_t {
    kGptqV1 = 0,   // GPTQ; zero points are stored minus 1
    kGptqV2 = 1,   // GPTQ; zero points are stored as they are
    kAwqGemm = 2,  // AWQ version "gemm"
};

// "gptq", "gptq_v2" or "awq gemm".
std::string_view int4_format_name(Int4Format format) noexcept;

struct Int4Config {
    Int4Format format = Int4Format::kGptqV1;
    // Input columns that share one scale and zero point; 0: the whole row (-1 in the file).
    int64_t group_size = 0;
    // The file says the weights are symmetric, so every zero point must be 8.
    bool symmetric = false;
    // GPTQ only: the file says that the columns were not reordered, so g_idx may be missing.
    bool natural_order = false;
};

}  // namespace ulie::models
