// SPDX-License-Identifier: Apache-2.0
// int4_weights.cpp: unpacks GPTQ and AWQ INT4 tensors and turns them into FP32.

#include "int4_weights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace ulie::models {

namespace {

constexpr std::size_t kPerWord = 8;        // 4-bit codes in one i32
constexpr uint32_t kV1StoredZeroOf0 = 15;  // what 0 - 1 leaves in four bits
// AWQ GEMM: nibble i of a word holds output kAwqOutput[i] of the word's eight.
constexpr std::array<std::size_t, kPerWord> kAwqOutput = {0, 2, 4, 6, 1, 3, 5, 7};

std::string shape_text(std::span<const int64_t> shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        out += (i != 0 ? ", " : "") + std::to_string(shape[i]);
    }
    return out + "]";
}

bool is_float(DType d) {
    return d == DType::kF32 || d == DType::kF16 || d == DType::kBF16;
}

// Columns per group for a row of `cols`.
std::size_t columns_per_group(const Int4Config& config, std::size_t cols) {
    if (config.group_size <= 0 || static_cast<uint64_t>(config.group_size) >= cols) {
        return cols;
    }
    return static_cast<std::size_t>(config.group_size);
}

// The tensor's bytes, or nullptr info for an optional tensor that is not there.
struct Found {
    const loader::TensorInfo* info = nullptr;
    std::span<const std::byte> bytes;
};

Result<Found> find_tensor(const loader::WeightSource& source, const Int4TensorShape& want) {
    const loader::TensorInfo* t = source.find(want.name);
    if (t == nullptr) {
        if (want.required) {
            return Status::invalid_argument(want.name + ": missing");
        }
        return Found{};
    }
    if (t->shape != want.shape) {
        return Status::invalid_argument(want.name + ": shape " + shape_text(t->shape) +
                                        ", expected " + shape_text(want.shape));
    }
    if (want.integer ? t->dtype != DType::kI32 : !is_float(t->dtype)) {
        return Status::invalid_argument(want.name + ": " + std::string(dtype_name(t->dtype)) +
                                        ", expected " +
                                        (want.integer ? "i32" : "f32, f16 or bf16"));
    }
    return Found{.info = t, .bytes = source.bytes(*t)};
}

// Element i of a tensor that may start at any address. The loader refuses big-endian hosts.
template <class T>
T element(std::span<const std::byte> bytes, std::size_t i) {
    T v{};
    std::memcpy(&v, bytes.data() + (i * sizeof(T)), sizeof(T));
    return v;
}

// GPTQ: qweight is [cols / 8, rows]; a word holds eight neighbouring columns, the first in the low
// four bits. That is also how Int4Weights stores them, so whole words move.
void unpack_gptq_codes(std::span<const std::byte> qweight, Int4Weights& w) {
    constexpr std::size_t kBlock = 64;  // rows per block, so that writes stay in the cache
    const std::size_t words = w.cols / kPerWord;
    for (std::size_t r0 = 0; r0 < w.rows; r0 += kBlock) {
        const std::size_t r1 = std::min(r0 + kBlock, w.rows);
        for (std::size_t c = 0; c < words; ++c) {
            for (std::size_t r = r0; r < r1; ++r) {
                std::memcpy(w.codes.data() + (r * w.row_stride()) + (c * 4),
                            qweight.data() + (((c * w.rows) + r) * 4), 4);
            }
        }
    }
}

// AWQ: qweight is [cols, rows / 8]; a word holds eight neighbouring rows in the order kAwqOutput.
void unpack_awq_codes(std::span<const std::byte> qweight, Int4Weights& w) {
    constexpr std::size_t kBlock = 16;  // words per block: one cache line of the file
    const std::size_t words = w.rows / kPerWord;
    for (std::size_t w0 = 0; w0 < words; w0 += kBlock) {
        const std::size_t w1 = std::min(w0 + kBlock, words);
        for (std::size_t c = 0; c < w.cols; ++c) {
            const uint32_t shift = c % 2 == 0 ? 0 : 4;
            for (std::size_t i = w0; i < w1; ++i) {
                const auto word = element<uint32_t>(qweight, (c * words) + i);
                for (std::size_t n = 0; n < kPerWord; ++n) {
                    const std::size_t row = (i * kPerWord) + kAwqOutput[n];
                    w.codes[(row * w.row_stride()) + (c / 2)] |=
                        static_cast<uint8_t>(((word >> (4 * n)) & 0xFU) << shift);
                }
            }
        }
    }
}

// Why a file that says it is symmetric may have another zero point than 8.
std::string_view likely_cause(Int4Format format, uint32_t zero) {
    // v1 stores the zero point minus 1, v2 the zero point: under the other label, 8 is off by one.
    if (format == Int4Format::kGptqV1 && zero == kInt4SymmetricZero + 1) {
        return "these are probably v2 words, and config.json has no checkpoint_format gptq_v2";
    }
    if (format == Int4Format::kGptqV2 && zero + 1 == kInt4SymmetricZero) {
        return "these are probably v1 words, and checkpoint_format gptq_v2 is wrong";
    }
    return "sym: true is probably wrong, or the file is damaged";
}

// qzeros is [groups, rows / 8] in every format, with the nibble order of the format.
Status unpack_zeros(const Int4Config& config, const Found& qzeros, Int4Weights& w) {
    const bool awq = config.format == Int4Format::kAwqGemm;
    const std::size_t groups = w.groups();
    const std::size_t words = w.rows / kPerWord;
    for (std::size_t g = 0; g < groups; ++g) {
        for (std::size_t i = 0; i < words; ++i) {
            const auto word = element<uint32_t>(qzeros.bytes, (g * words) + i);
            for (std::size_t n = 0; n < kPerWord; ++n) {
                const std::size_t row = (i * kPerWord) + (awq ? kAwqOutput[n] : n);
                uint32_t zero = (word >> (4 * n)) & 0xFU;
                const auto where = [&] {
                    return qzeros.info->name + ": output " + std::to_string(row) + ", group " +
                           std::to_string(g);
                };
                if (config.format == Int4Format::kGptqV1) {
                    if (zero == kV1StoredZeroOf0) {
                        return Status::unsupported(
                            where() +
                            " stores 15, which tools read as zero point 0 or as 16. The file was "
                            "probably damaged when it was written, because AutoGPTQ overwrites the "
                            "zero points after a 0. Use a symmetric file, one with "
                            "checkpoint_format gptq_v2, or an AWQ file");
                    }
                    ++zero;
                }
                if (config.symmetric && zero != kInt4SymmetricZero) {
                    return Status::invalid_argument(where() + " has zero point " +
                                                    std::to_string(zero) +
                                                    ", but a symmetric file must have 8; " +
                                                    std::string(likely_cause(config.format, zero)));
                }
                w.zeros[(row * groups) + g] = static_cast<uint8_t>(zero);
            }
        }
    }
    return {};
}

Status unpack_scales(const Found& scales, Int4Weights& w) {
    w.scale_type = scales.info->dtype;
    const std::size_t groups = w.groups();
    for (std::size_t g = 0; g < groups; ++g) {
        for (std::size_t r = 0; r < w.rows; ++r) {
            const std::size_t i = (g * w.rows) + r;
            float s = 0.0F;
            switch (scales.info->dtype) {
                case DType::kF16:
                    s = f16_bits_to_f32(element<uint16_t>(scales.bytes, i));
                    break;
                case DType::kBF16:
                    s = bf16_bits_to_f32(element<uint16_t>(scales.bytes, i));
                    break;
                default:  // find_tensor lets only FP32 through here
                    s = element<float>(scales.bytes, i);
                    break;
            }
            if (!std::isfinite(s)) {
                return Status::invalid_argument(scales.info->name + ": output " +
                                                std::to_string(r) + ", group " + std::to_string(g) +
                                                " is not a finite number");
            }
            w.scales[(r * groups) + g] = s;
        }
    }
    return {};
}

// g_idx holds the group of every column. It is a reordering of 0, 0, .., 1, 1, .., so each group
// must have exactly group_size columns, the last one what is left. The order is a stable sort.
Status unpack_order(const Found& g_idx, Int4Weights& w) {
    const std::size_t groups = w.groups();
    std::vector<std::size_t> next(groups);  // the next free place of each group
    for (std::size_t g = 0; g < groups; ++g) {
        next[g] = g * w.group_size;
    }
    std::vector<int32_t> order(w.cols);
    bool natural = true;
    for (std::size_t c = 0; c < w.cols; ++c) {
        const auto g = element<int32_t>(g_idx.bytes, c);
        const auto where = [&] {
            return g_idx.info->name + ": column " + std::to_string(c);
        };
        if (g < 0 || static_cast<std::size_t>(g) >= groups) {
            return Status::invalid_argument(where() + " is in group " + std::to_string(g) +
                                            ", but there are " + std::to_string(groups) +
                                            " groups");
        }
        const auto group = static_cast<std::size_t>(g);
        const std::size_t place = next[group]++;
        if (place >= std::min((group + 1) * w.group_size, w.cols)) {
            return Status::invalid_argument(where() + " is one too many in group " +
                                            std::to_string(g) +
                                            "; the columns are not a "
                                            "reordering of groups of " +
                                            std::to_string(w.group_size));
        }
        order[place] = static_cast<int32_t>(c);
        natural = natural && place == c;
    }
    // Every column found a place of its own, so all places are taken.
    if (!natural) {
        w.order = std::move(order);
    }
    return {};
}

}  // namespace

Result<std::vector<Int4TensorShape>> int4_tensor_shapes(const Int4Config& config,
                                                        std::string_view module, std::size_t rows,
                                                        std::size_t cols) {
    const std::string name(module);
    const bool awq = config.format == Int4Format::kAwqGemm;
    constexpr std::size_t kMaxDim = std::numeric_limits<int32_t>::max();  // g_idx is i32
    const auto refuse = [&](const std::string& why) {
        return Status::invalid_argument(name + ": a [" + std::to_string(rows) + ", " +
                                        std::to_string(cols) + "] weight cannot be stored as " +
                                        std::string(int4_format_name(config.format)) + ": " + why);
    };
    if (rows == 0 || cols == 0 || rows > kMaxDim || cols > kMaxDim) {
        return refuse("a size is out of range");
    }
    if (rows % kPerWord != 0 || (!awq && cols % kPerWord != 0)) {
        return refuse(awq ? "the outputs must be a multiple of 8"
                          : "both sizes must be a multiple of 8");
    }
    if (awq && config.group_size > 0 &&
        static_cast<uint64_t>(cols) % static_cast<uint64_t>(config.group_size) != 0) {
        return refuse("the inputs must be a multiple of the group size " +
                      std::to_string(config.group_size));
    }
    const auto out = static_cast<int64_t>(rows);
    const auto in = static_cast<int64_t>(cols);
    const auto groups = static_cast<int64_t>(((cols - 1) / columns_per_group(config, cols)) + 1);
    constexpr auto kWord = static_cast<int64_t>(kPerWord);

    std::vector<Int4TensorShape> t;
    t.push_back({.name = name + ".qweight",
                 .shape = awq ? std::vector<int64_t>{in, out / kWord}
                              : std::vector<int64_t>{in / kWord, out},
                 .integer = true});
    t.push_back({.name = name + ".qzeros", .shape = {groups, out / kWord}, .integer = true});
    t.push_back({.name = name + ".scales", .shape = {groups, out}});
    if (!awq) {
        t.push_back({.name = name + ".g_idx",
                     .shape = {in},
                     .integer = true,
                     .required = !config.natural_order});
    }
    return t;
}

Result<Int4Weights> unpack_int4(const Int4Config& config, const loader::WeightSource& source,
                                std::string_view module, std::size_t rows, std::size_t cols) {
    ULIE_ASSIGN_OR_RETURN(const std::vector<Int4TensorShape> want,
                          int4_tensor_shapes(config, module, rows, cols));
    std::vector<Found> found;
    for (const Int4TensorShape& t : want) {
        ULIE_ASSIGN_OR_RETURN(const Found f, find_tensor(source, t));
        found.push_back(f);
    }
    // The file holds tensors of these sizes, so the sizes below are safe to compute and to
    // allocate.
    Int4Weights w;
    w.name = std::string(module);
    w.rows = rows;
    w.cols = cols;
    w.group_size = columns_per_group(config, cols);
    w.codes.resize(rows * w.row_stride());
    w.scales.resize(rows * w.groups());
    w.zeros.resize(rows * w.groups());

    ULIE_RETURN_IF_ERROR(unpack_zeros(config, found[1], w));
    ULIE_RETURN_IF_ERROR(unpack_scales(found[2], w));
    if (config.format == Int4Format::kAwqGemm) {
        unpack_awq_codes(found[0].bytes, w);
        return w;
    }
    if (found[3].info != nullptr) {
        ULIE_RETURN_IF_ERROR(unpack_order(found[3], w));
    }
    unpack_gptq_codes(found[0].bytes, w);
    return w;
}

Status dequantize_int4(const Int4Weights& w, std::span<float> out) {
    if (w.rows == 0 || out.size() / w.rows != w.cols || out.size() % w.rows != 0) {
        return Status::invalid_argument(w.name + ": the output holds " +
                                        std::to_string(out.size()) + " values, expected " +
                                        std::to_string(w.rows) + " x " + std::to_string(w.cols));
    }
    std::vector<uint32_t> group_of(w.cols);
    for (std::size_t place = 0; place < w.cols; ++place) {
        const std::size_t col = w.order.empty() ? place : static_cast<std::size_t>(w.order[place]);
        group_of[col] = static_cast<uint32_t>(place / w.group_size);
    }
    const std::size_t groups = w.groups();
    for (std::size_t r = 0; r < w.rows; ++r) {
        const float* scales = w.scales.data() + (r * groups);
        const uint8_t* zeros = w.zeros.data() + (r * groups);
        float* row = out.data() + (r * w.cols);
        for (std::size_t c = 0; c < w.cols; ++c) {
            const uint32_t g = group_of[c];
            const int step = static_cast<int>(w.code(r, c)) - static_cast<int>(zeros[g]);
            row[c] = static_cast<float>(step) * scales[g];
        }
    }
    return {};
}

}  // namespace ulie::models
