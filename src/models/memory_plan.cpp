// SPDX-License-Identifier: Apache-2.0
// memory_plan.cpp: plan_memory, buffer by buffer as gpu/gpu_llama_model.cpp takes them.
// GpuMemoryPlan.EqualsWhatTheModelAllocates and GpuInt4Model.TheMemoryPlanEqualsWhatIsAllocated
// (tests/unit/models_gpu/) compare the two on a GPU, so a buffer added there and not here fails a
// test.

#include "memory_plan.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "checked_math.h"
#include "memory_plan_int4.h"
#include "quantize_q8.h"
#include "ulie/dtype.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"
#include "ulie/status.h"

namespace ulie::models {

namespace {

constexpr uint64_t kPage = uint64_t{2} << 20U;

constexpr uint64_t round_up(uint64_t n, uint64_t unit) {
    return (n + unit - 1) / unit * unit;
}

// The sizes that several buffers share.
struct Sizes {
    explicit Sizes(const ModelConfig& c)
        : layers(static_cast<uint64_t>(c.num_hidden_layers)),
          hidden(static_cast<uint64_t>(c.hidden_size)),
          intermediate(static_cast<uint64_t>(c.intermediate_size)),
          vocab(static_cast<uint64_t>(c.vocab_size)),
          heads(static_cast<uint64_t>(c.num_attention_heads)),
          kv_heads(static_cast<uint64_t>(c.num_key_value_heads)),
          head_dim(static_cast<uint64_t>(c.head_dim)) {}

    uint64_t layers;
    uint64_t hidden;
    uint64_t intermediate;
    uint64_t vocab;
    uint64_t heads;
    uint64_t kv_heads;
    uint64_t head_dim;
};

// INT8 and INT4: the projections are packed, the embedding and the LM head stay in 16 bits.
bool packed(const MemorySettings& s) {
    return s.int4.has_value() || s.weight_dtype == DType::kI8;
}

// A projection that an INT4 checkpoint left as floats.
bool left_as_float(const MemorySettings& s, const std::string& name) {
    return s.int4 && std::ranges::find(s.int4->floats, name) != s.int4->floats.end();
}

void add_projection(BufferSum& sum, const MemorySettings& s, const std::string& name, uint64_t rows,
                    uint64_t cols) {
    if (left_as_float(s, name)) {
        sum.add(rows * cols * sizeof(uint16_t));
    } else if (s.int4) {
        sum.add(int4_weight_bytes(rows, cols, *s.int4).total());  // one buffer
    } else if (s.weight_dtype == DType::kI8) {
        const uint64_t stride = q8_stride(cols);
        sum.add(rows * stride);
        sum.add(rows * (stride / kQ8GroupSize) * sizeof(uint16_t));
    } else {
        sum.add(rows * cols * dtype_size(s.weight_dtype));
    }
}

void add_weights(BufferSum& sum, const ModelConfig& config, const MemorySettings& s) {
    const uint64_t table_bytes = packed(s) ? sizeof(uint16_t) : dtype_size(s.weight_dtype);
    for (const ExpectedTensor& t : expected_weights(config)) {
        const auto rows = static_cast<uint64_t>(t.shape.front());
        if (t.shape.size() == 1) {
            sum.add(rows * sizeof(float));  // norms and biases
            continue;
        }
        const auto cols = static_cast<uint64_t>(t.shape.back());
        if (t.name == "lm_head.weight" && config.tie_word_embeddings) {
            continue;  // the embedding serves both, also when the file holds a copy
        }
        if (t.name == "lm_head.weight" || t.name == "model.embed_tokens.weight") {
            sum.add(rows * cols * table_bytes);
        } else {
            add_projection(sum, s, t.name, rows, cols);
        }
    }
    sum.add(static_cast<uint64_t>(config.head_dim) / 2 * sizeof(float));  // RoPE frequencies
}

void add_kv(BufferSum& sum, const Sizes& m, const MemorySettings& s) {
    const uint64_t rows = uint64_t{s.num_blocks} * s.block_size * m.kv_heads;
    for (uint64_t layer = 0; layer < m.layers; ++layer) {
        if (s.kv_dtype == DType::kI8) {
            sum.add(rows * m.head_dim * sizeof(uint16_t));  // keys, FP16
            sum.add(rows * m.head_dim);                     // values, int8
            sum.add(rows * sizeof(float));                  // one scale per value row
        } else {
            sum.add(rows * m.head_dim * sizeof(float));
            sum.add(rows * m.head_dim * sizeof(float));
        }
    }
}

// The block of step inputs: token ids, positions, page table, slots and tiles, each section on its
// own 256 bytes.
uint64_t input_bytes(const Sizes& m, const MemorySettings& s) {
    const uint64_t t = s.max_tokens;
    const uint64_t seqs = s.max_seqs;
    uint64_t bytes = 0;
    for (const uint64_t section :
         {t * 4, t * 4, t * 4, seqs * 4, (seqs + 1) * 4, seqs * s.max_blocks_per_seq * 4, t * 8,
          t * 8, m.layers * 4, uint64_t{3} * 4}) {
        bytes += round_up(section, 256);
    }
    return bytes;
}

// Split-KV decode attention: a partial result per sequence, head and range of the longest context.
uint64_t split_kv_bytes(const Sizes& m, const MemorySettings& s) {
    if (s.split_kv_chunk == 0) {
        return 0;
    }
    constexpr uint64_t kMaxSplits = 64;
    const uint64_t context = uint64_t{s.max_blocks_per_seq} * s.block_size;
    const uint64_t splits =
        std::min(kMaxSplits, (context + s.split_kv_chunk - 1) / s.split_kv_chunk);
    return splits > 1 ? s.max_seqs * m.heads * splits * (m.head_dim + 2) * sizeof(float) : 0;
}

void add_workspace(BufferSum& sum, const Sizes& m, const MemorySettings& s) {
    const uint64_t t = s.max_tokens;
    const uint64_t seqs = s.max_seqs;
    const uint64_t widest = std::max({m.hidden, m.heads * m.head_dim, m.intermediate});
    // hidden, normed, proj; q, attn; k, v; gate, up; the rows whose logits are wanted.
    for (const uint64_t floats :
         {t * m.hidden, t * m.hidden, t * m.hidden, t * m.heads * m.head_dim,
          t * m.heads * m.head_dim, t * m.kv_heads * m.head_dim, t * m.kv_heads * m.head_dim,
          t * m.intermediate, t * m.intermediate, seqs * m.hidden}) {
        sum.add(floats * sizeof(float));
    }
    if (packed(s) || s.weight_dtype != DType::kF32) {
        // GEMM inputs in 16 bits: always for the LM head, for projections in 16 bits, and for the
        // INT4 kernels that round their activations.
        const bool projections =
            !packed(s) || (s.int4 && !s.int4->floats.empty()) || (s.int4 && t > s.q4_bf16_over);
        const uint64_t tiles = s.int4 && t > s.q4_tiles_over ? int4_tile_values(t, widest) : 0;
        sum.add(std::max({projections ? t * widest : 0, tiles, seqs * m.hidden}) *
                sizeof(uint16_t));
    }
    if (packed(s) && t > s.widen_over) {
        // Steps this large widen the packed rows to FP32, 2^23 values at a time.
        sum.add(std::max(uint64_t{1} << 23U, widest) * sizeof(float));
    }
    sum.add(seqs * m.vocab * sizeof(float));  // logits
    sum.add(t * sizeof(int32_t));             // zero ids, for biases
    sum.add(input_bytes(m, s));
    sum.add(split_kv_bytes(m, s));
}

Status check_dtypes(const MemorySettings& s) {
    if (!s.int4 && s.weight_dtype != DType::kF32 && s.weight_dtype != DType::kBF16 &&
        s.weight_dtype != DType::kF16 && s.weight_dtype != DType::kI8) {
        return Status::invalid_argument(
            "memory plan: weight dtype must be f32, bf16, f16 or i8, or i4 with the layout of the "
            "checkpoint, not " +
            std::string(dtype_name(s.weight_dtype)));
    }
    if (s.kv_dtype != DType::kF32 && s.kv_dtype != DType::kI8) {
        return Status::invalid_argument("memory plan: KV dtype must be f32 or i8, not " +
                                        std::string(dtype_name(s.kv_dtype)));
    }
    return {};
}

}  // namespace

void BufferSum::add(uint64_t bytes) noexcept {
    if (bytes > kPage / 2) {
        large_ += bytes;
        pages_ += round_up(bytes, kPage) / kPage;
    } else {
        small_ += bytes;
    }
}

uint64_t BufferSum::in_pages() const noexcept {
    return (pages_ * kPage) + round_up(small_, kPage);
}

uint64_t kv_block_bytes(const ModelConfig& config, DType kv_dtype, std::size_t block_size) {
    const Sizes m(config);
    const uint64_t row =
        kv_dtype == DType::kI8 ? (m.head_dim * 3) + sizeof(float) : m.head_dim * 2 * sizeof(float);
    return m.layers * block_size * m.kv_heads * row;
}

Result<MemoryPlan> plan_memory(const ModelConfig& config, const MemorySettings& settings) {
    ULIE_RETURN_IF_ERROR(check_dtypes(settings));
    // The config and the step limits are capped where they are read; the pool size is not.
    if (!core::checked_mul(uint64_t{settings.num_blocks},
                           kv_block_bytes(config, settings.kv_dtype, settings.block_size))) {
        return Status::out_of_range("memory plan: a KV cache of " +
                                    std::to_string(settings.num_blocks) +
                                    " blocks is too large for this machine");
    }
    const Sizes m(config);
    BufferSum sum;
    MemoryPlan plan;
    add_weights(sum, config, settings);
    plan.weights = sum.bytes();
    add_kv(sum, m, settings);
    plan.kv = sum.bytes() - plan.weights;
    add_workspace(sum, m, settings);
    plan.workspace = sum.bytes() - plan.weights - plan.kv;
    plan.in_pages = sum.in_pages();
    return plan;
}

}  // namespace ulie::models
