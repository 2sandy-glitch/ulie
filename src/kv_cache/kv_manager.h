// SPDX-License-Identifier: Apache-2.0
// kv_cache/kv_manager.h: KvManager, the scheduler-facing KV interface over pool and tables.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

#include "kv_cache/blocks/block_pool.h"
#include "kv_cache/blocks/block_table.h"
#include "kv_cache/blocks/block_table_diff.h"
#include "kv_cache/hashing/block_hash.h"
#include "kv_cache/kv_types.h"
#include "kv_cache/page_table/csr_page_table.h"
#include "ulie/status.h"

// FR-S11: the scheduler only calls can_allocate, allocate_slots, free and prefix_hit; it never
// touches blocks. The engine also takes the staged diffs (D28) and the CSR export (FR-K09) each
// step. One engine thread owns this object (D28); it is not thread-safe.
//
// Prefix caching (T31): register_full_blocks keys a request's full blocks as their KV is written;
// attach_prefix gives a new request the cached blocks of its longest matching prefix. A block is
// matched by its hash chain (each block's hash includes its parent's) and then by a full compare
// of tokens, parent and extras, so a hash collision is a miss. Freed keyed blocks stay cached on
// the evictable LRU until allocate() reuses them.

namespace ulie::kv {

class KvManager {
public:
    static Result<KvManager> create(const BlockPoolConfig& config);

    // True when allocate_slots(request, k) would succeed now (unknown request: an empty table).
    [[nodiscard]] bool can_allocate(RequestId request, int64_t k) const;

    // Reserves slots for k more tokens of `request`, creating its table on first use. All or
    // nothing. Returns the copy-on-write copies the engine must run before this step's KV write
    // (empty unless the request was forked and shares its partly filled last block).
    Result<std::vector<BlockCopy>> allocate_slots(RequestId request, int64_t k);

    // Releases every block of `request` and forgets it. Unknown request (or a second free):
    // kNotFound.
    Status free(RequestId request);

    // child shares all of parent's blocks (FR-K19). child must not exist yet.
    Status fork(RequestId parent, RequestId child);

    // Sliding window (T37). Call after a step's forward: the next query sits at position
    // num_tokens and sees keys num_tokens - window + 1 .. num_tokens, so blocks wholly before
    // that are given back (kReplace diffs to kNullBlock). Only safe when every layer uses this
    // window, as all layers share one table. window 0 frees nothing. Returns the number freed.
    // kNotFound for an unknown request, kInvalidArgument for a negative window.
    Result<int64_t> free_outside_window(RequestId request, int64_t window);

    // Keys the full blocks of `request` covered by `tokens` (its token ids from position 0) so a
    // later prefix_hit can find them. A block whose hash another block already holds is skipped.
    Status register_full_blocks(RequestId request, std::span<const int32_t> tokens,
                                const BlockHashExtras& extras);

    // Leading tokens of `tokens` whose full blocks are cached (hash hit confirmed by a token
    // compare). Takes no refs.
    [[nodiscard]] int64_t prefix_hit(std::span<const int32_t> tokens,
                                     const BlockHashExtras& extras) const;

    // Creates the table of a new `request` from the cached blocks of its longest cached prefix,
    // at most `max_tokens` tokens (whole blocks only), taking a ref on each. Returns the tokens
    // attached; 0 creates no table. The caller keeps max_tokens below the request's token count,
    // so at least one token is computed and there are logits to sample from. A request that
    // already has a table is kAlreadyExists.
    Result<int64_t> attach_prefix(RequestId request, std::span<const int32_t> tokens,
                                  const BlockHashExtras& extras, int64_t max_tokens);

    // Staged diffs since the last call, oldest first; clears them.
    [[nodiscard]] std::vector<BlockTableDiff> take_diffs();

    // CSR page table for a batch, in the given order. Unknown request: kNotFound.
    [[nodiscard]] Result<CsrPageTable> export_csr(std::span<const RequestId> batch) const;

    // nullptr when unknown.
    [[nodiscard]] const BlockTable* table(RequestId request) const;

    [[nodiscard]] const BlockPool& pool() const noexcept { return pool_; }

    [[nodiscard]] size_t num_requests() const noexcept { return tables_.size(); }

    // Every table as plain ids (to compare against a diff replay).
    [[nodiscard]] PageTableMirror snapshot() const;

    // The full accounting invariant: pool lists and states consistent, free + used + evictable ==
    // total, each block's ref count equals the number of tables holding it, no table holds a block
    // twice, every table has exactly ceil(num_tokens / block_size) blocks. kInternal if broken.
    [[nodiscard]] Status check_invariants() const;

private:
    explicit KvManager(BlockPool pool) : pool_(std::move(pool)) {}

    BlockPool pool_;
    std::unordered_map<RequestId, BlockTable> tables_;

    // Per request: leading full blocks already keyed and the hash of the last one, so
    // register_full_blocks hashes each block once instead of from block 0 every step.
    struct Registered {
        size_t blocks = 0;
        BlockHash parent = kRootParent;
    };

    std::unordered_map<RequestId, Registered> registered_;
    std::vector<BlockTableDiff> diffs_;
};

}  // namespace ulie::kv
