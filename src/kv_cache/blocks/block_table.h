// SPDX-License-Identifier: Apache-2.0
// kv_cache/blocks/block_table.h: BlockTable, one sequence's ordered block ids and token count.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "kv_cache/blocks/block_pool.h"
#include "kv_cache/kv_types.h"
#include "ulie/status.h"

// Logical block i of a sequence holds token positions [i * block_size, (i + 1) * block_size). The
// table holds a ref on each of its blocks, except kNullBlock slots: blocks a sliding window no
// longer sees (release_before), always a prefix of the table. num_tokens counts reserved slots:
// append_slots(k) grows it by k before the forward writes those k tokens' KV.
//
// Copy-on-write (FR-K19, ADR-0016 amendment): fork() shares every block (ref + 1). Only a holder
// of a ref-1 block may write into it. A write lands in the last block when it is partly filled; if
// that block is shared, append_slots first swaps in a new block and returns a BlockCopy the engine
// must run before the KV write. Full shared blocks are never written, so they are never copied.

namespace ulie::kv {

struct AppendResult {
    std::vector<BlockId> new_blocks;  // appended at the end, in order
    std::optional<BlockCopy> copy;    // copy-on-write of the last block, if any
    int32_t copied_index = -1;        // table index the copy replaced, -1 if none
};

class BlockTable {
public:
    [[nodiscard]] const std::vector<BlockId>& blocks() const noexcept { return blocks_; }

    [[nodiscard]] int64_t num_tokens() const noexcept { return num_tokens_; }

    // True when the next written token lands in a partly filled block that another table shares.
    [[nodiscard]] bool needs_copy_before_write(const BlockPool& pool) const;

    // Blocks append_slots(k) would take from the pool, including a copy-on-write block. -1 when
    // k is negative or num_tokens + k overflows.
    [[nodiscard]] int64_t blocks_needed(const BlockPool& pool, int64_t k) const;

    // Reserves slots for k more tokens. All or nothing: kResourceExhausted leaves the table and
    // the pool unchanged.
    Result<AppendResult> append_slots(BlockPool& pool, int64_t k);

    // A new table sharing every block (each ref + 1), with the same token count.
    Result<BlockTable> fork(BlockPool& pool) const;

    // A new table holding `blocks`, all full, each taking one more ref (an evictable block is
    // revived). Prefix caching (T31) attaches cached blocks this way. All or nothing.
    static Result<BlockTable> adopt(BlockPool& pool, std::span<const BlockId> blocks);

    // Sliding window (T37): gives back blocks 0 .. n_blocks - 1 (each loses this table's ref)
    // and puts kNullBlock in their slots, so later positions keep their blocks. Already-null slots
    // are skipped. Returns the table indices freed, in order. kInvalidArgument when n_blocks is
    // negative, past the table, or takes a partly filled last block (the next write lands there).
    Result<std::vector<int32_t>> release_before(BlockPool& pool, int64_t n_blocks);

    // Drops every ref, last block first (FR-K08: a prefix's tail is evicted before its head), and
    // empties the table.
    Status release(BlockPool& pool);

private:
    std::vector<BlockId> blocks_;
    int64_t num_tokens_ = 0;
};

}  // namespace ulie::kv
