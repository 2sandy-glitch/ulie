// SPDX-License-Identifier: Apache-2.0
// kv_cache/kv_types.h: block ids, request ids and the copy-on-write copy order.
#pragma once

#include <cstdint>

// Device-neutral bookkeeping types of the paged KV cache (T12). A block id names one physical
// block of the pool; what bytes a block holds and where they sit is the backend's business (D30),
// so nothing here knows a byte offset.

namespace ulie::kv {

// Index of a physical block, 0..num_blocks-1. int32 because the CSR page table that kernels and
// FlashInfer read is int32 (FR-K09).
using BlockId = int32_t;

// The null / sentinel id: never a real block.
inline constexpr BlockId kNullBlock = -1;

// The scheduler's id for one sequence. Opaque to the KV cache.
using RequestId = uint64_t;

// Copy-on-write order (FR-K19): before the KV write of this step, copy every byte of block `src`
// into block `dst`. The engine runs all copies of a step as one batched device copy.
struct BlockCopy {
    BlockId src = kNullBlock;
    BlockId dst = kNullBlock;

    friend bool operator==(const BlockCopy&, const BlockCopy&) = default;
};

}  // namespace ulie::kv
