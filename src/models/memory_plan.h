// SPDX-License-Identifier: Apache-2.0
// models/memory_plan.h: the device memory GpuLlamaModel takes for a model and its settings,
// calculated from the model's config before anything is loaded (T49, D32). Pure logic: no device.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include "memory_plan_int4.h"
#include "ulie/dtype.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models {

// Adds up device buffers. Drivers hand out whole pages, so buffers take more than their own bytes:
// one over 1 MiB gets 2 MiB pages of its own, smaller ones share pages. Measured with CUDA on an
// RTX 3050 under WSL2; for other drivers in_pages() is an estimate.
class BufferSum {
public:
    void add(uint64_t bytes) noexcept;

    // What is asked for: the least that any driver can take.
    [[nodiscard]] uint64_t bytes() const noexcept { return large_ + small_; }

    // The same buffers in whole pages.
    [[nodiscard]] uint64_t in_pages() const noexcept;

private:
    uint64_t large_ = 0;  // bytes in buffers that get pages of their own
    uint64_t small_ = 0;  // bytes in buffers that share pages
    uint64_t pages_ = 0;  // pages of the large buffers
};

// NOLINTBEGIN(readability-redundant-member-init): {} for GCC's -Wmissing-field-initializers
// What decides how much memory a model takes: GpuModelLimits and the dtypes of GpuKernelOptions.
struct MemorySettings {
    // Storage of the projections: kF32, kBF16, kF16, kI8, or kI4 with `int4`. With kI8 and kI4 the
    // embedding and the LM head stay in 16 bits. Norms and biases are FP32 in every case.
    DType weight_dtype = DType::kF32;
    DType kv_dtype = DType::kF32;        // kF32, or kI8 for int8 values and FP16 keys
    std::size_t max_tokens = 0;          // per step
    std::size_t max_seqs = 0;            // per step
    std::size_t max_blocks_per_seq = 0;  // longest page-table row
    std::size_t num_blocks = 0;          // the KV pool
    std::size_t block_size = 0;          // tokens per KV block
    std::size_t split_kv_chunk = 0;      // 0: no split-KV workspace
    std::optional<Int4Layout> int4{};    // set: the projections are INT4 and weight_dtype is unused
    // INT8 and INT4: steps of more tokens than this widen the weights to FP32 in scratch memory.
    std::size_t widen_over = 32;
    // INT4: steps of more tokens than this round their activations to BF16, in the tiles of
    // q4_tensor_core or row by row for q4_widen_bf16. The default is never.
    std::size_t q4_tiles_over = std::numeric_limits<std::size_t>::max();
    std::size_t q4_bf16_over = std::numeric_limits<std::size_t>::max();
};

// NOLINTEND(readability-redundant-member-init)

// Device bytes by what they are for. The sum of the buffers ULIE asks for, to the byte; the driver
// takes a little more (whole pages, kernel code, the BLAS library's own memory).
struct MemoryPlan {
    uint64_t weights = 0;
    uint64_t kv = 0;
    uint64_t workspace = 0;
    uint64_t in_pages = 0;  // all three as BufferSum::in_pages

    [[nodiscard]] uint64_t total() const noexcept { return weights + kv + workspace; }
};

// Bytes of one KV block (block_size tokens) over all layers.
uint64_t kv_block_bytes(const ModelConfig& config, DType kv_dtype, std::size_t block_size);

// kInvalidArgument for a dtype that GpuLlamaModel does not store and for kI4 without `int4`,
// kOutOfRange when the KV pool is too large for 64 bits. `config` must come from
// parse_model_config, which caps every size.
Result<MemoryPlan> plan_memory(const ModelConfig& config, const MemorySettings& settings);

}  // namespace ulie::models
