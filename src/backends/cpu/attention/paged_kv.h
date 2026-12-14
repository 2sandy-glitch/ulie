// SPDX-License-Identifier: Apache-2.0
// backends/cpu/attention/paged_kv.h: the CPU backend's paged KV storage (T14), its byte layout
// (D30), the paged KV write and paged attention kernels.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/cpu/cpu_kernels.h"
#include "ulie/status.h"

// Layout (D30: the backend owns the bytes inside a block; the KV manager only hands out block
// ids). Per layer, one key buffer and one value buffer, each
//
//     [num_blocks][block_size][kv_heads][head_dim]  float32  ("NHD" blocks, per layer)
//
// Token slot s = block_id * block_size + offset is the row s of that buffer, so a token's keys for
// all KV heads are one contiguous row of kv_heads * head_dim floats, exactly the row layout of
// ContiguousKvCache. The page table (CSR indptr / indices, engine-wide, ADR-0016) maps a
// sequence's logical block i (positions [i * block_size, (i + 1) * block_size)) to a block id.
//
// Why per layer and NHD: the attention kernel reads one layer at a time and one KV head row per
// key, so a key's head row is contiguous (one dot product); the all-layer-contiguous block D30
// allows is a later choice for offload (one copy per block), not needed on the CPU yet.

namespace ulie::cpu {

// Sizes of the CPU paged KV storage.
struct CpuKvLayout {
    std::size_t num_layers = 0;
    std::size_t num_blocks = 0;
    std::size_t block_size = 0;  // tokens per block
    std::size_t kv_heads = 0;
    std::size_t head_dim = 0;

    // Floats in one token row: kv_heads * head_dim.
    [[nodiscard]] std::size_t row_floats() const noexcept { return kv_heads * head_dim; }

    // Bytes one block takes over all layers, keys and values: what BlockPool's
    // num_blocks_for_budget divides a memory budget by.
    [[nodiscard]] std::size_t bytes_per_block() const noexcept {
        return num_layers * 2 * block_size * row_floats() * sizeof(float);
    }
};

// One layer of the paged storage, as the kernels see it. Block b, offset r is row
// (b * block_size + r) of k and of v.
struct PagedKvLayer {
    float* k = nullptr;
    float* v = nullptr;
    std::size_t num_blocks = 0;
    std::size_t block_size = 0;
    std::size_t kv_heads = 0;
    std::size_t head_dim = 0;
};

// The storage: allocated once (zero-filled) at creation; no allocation per token.
class CpuPagedKvCache {
public:
    // kInvalidArgument for a zero size; kOutOfRange when the total size overflows.
    static Result<CpuPagedKvCache> create(const CpuKvLayout& layout);

    [[nodiscard]] const CpuKvLayout& layout() const noexcept { return layout_; }

    // The view of `layer` (< num_layers, else ULIE_CHECK).
    [[nodiscard]] PagedKvLayer layer(std::size_t layer);

    // Copies every layer's keys and values of block src into block dst (the copy-on-write copy,
    // kv::BlockCopy). kOutOfRange for an id outside the pool.
    Status copy_block(int32_t src, int32_t dst);

private:
    explicit CpuPagedKvCache(const CpuKvLayout& layout);

    CpuKvLayout layout_;
    std::vector<std::vector<float>> keys_;    // per layer
    std::vector<std::vector<float>> values_;  // per layer
};

// Slot of token position `pos` of the sequence whose block ids are blocks[0, n_blocks):
// blocks[pos / block_size] * block_size + pos % block_size. kOutOfRange when pos is negative,
// past the sequence's blocks, or the block id is outside [0, num_blocks).
Result<int64_t> paged_slot(const int32_t* blocks, std::size_t n_blocks, std::size_t num_blocks,
                           std::size_t block_size, int64_t pos);

// Paged KV write: copies row t of k and v ([n, kv_heads, head_dim]) into slot slots[t] of the
// layer. kOutOfRange for a slot outside the layer. A plain row copy: there is no SIMD variant.
Status paged_kv_write(const PagedKvLayer& layer, const int64_t* slots, std::size_t n,
                      const float* k, const float* v);

// Paged causal grouped-query attention over a flattened batch of tokens from many sequences.
// Token t belongs to page-table row token_seq[t] and sits at position positions[t]; it sees that
// sequence's keys at positions first_visible_key(positions[t], window) .. positions[t] (written
// to the cache before the call, this step's keys included). Block ids of blocks wholly before
// that first key are never read or checked, so they may be freed (-1, T37). q and out are
// [n_tokens, n_heads, head_dim]. Query head h reads KV head h / (n_heads / n_kv_heads).
struct PagedAttentionArgs {
    std::size_t n_tokens = 0;
    std::size_t n_heads = 0;
    std::size_t n_kv_heads = 0;
    std::size_t head_dim = 0;
    float scale = 0.0F;
    const float* q = nullptr;
    float* out = nullptr;
    const int32_t* positions = nullptr;  // [n_tokens]
    const int32_t* token_seq = nullptr;  // [n_tokens], each < n_seqs
    std::size_t n_seqs = 0;
    const int32_t* indptr = nullptr;   // [n_seqs + 1], CSR page table
    const int32_t* indices = nullptr;  // block ids
    std::size_t window = 0;            // sliding window (T37); 0: full causal
};

// The kernel. Per token and head, in this order (the same order as attention_causal, so a
// sequence gives bit-identical output either way): score_j = scale * dot(q, k_j) for each visible
// key in position order, softmax over them, then out = 0 and out += p_j * v_j (axpy) in position
// order. Uses kernels.dot, kernels.softmax and kernels.axpy. Each token's output depends only on
// its own query and its sequence's keys, never on the other tokens of the batch.
// kInvalidArgument / kOutOfRange for bad shapes, positions, rows or block ids.
Status paged_attention(const CpuKernels& kernels, const PagedAttentionArgs& args,
                       const PagedKvLayer& kv);

// The scalar oracle: the same maths as naive loops with double sums and a double softmax.
Status paged_attention_ref(const PagedAttentionArgs& args, const PagedKvLayer& kv);

}  // namespace ulie::cpu
