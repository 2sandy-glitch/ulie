// SPDX-License-Identifier: Apache-2.0
// block_table.cpp: append with copy-on-write, fork and release of one sequence's blocks.

#include "kv_cache/blocks/block_table.h"

#include <cstddef>
#include <limits>
#include <ranges>
#include <string>
#include <utility>

namespace ulie::kv {

bool BlockTable::needs_copy_before_write(const BlockPool& pool) const {
    if (blocks_.empty() || num_tokens_ % pool.block_size() == 0) {
        return false;  // the next token starts a new block
    }
    return pool.ref_count(blocks_.back()).value_or(0) > 1;
}

int64_t BlockTable::blocks_needed(const BlockPool& pool, int64_t k) const {
    if (k < 0 || k > std::numeric_limits<int64_t>::max() - num_tokens_) {
        return -1;
    }
    const int64_t bs = pool.block_size();
    const int64_t total = num_tokens_ + k;
    const int64_t want = (total / bs) + (total % bs != 0 ? 1 : 0);
    const int64_t grow = want - static_cast<int64_t>(blocks_.size());
    const bool cow = k > 0 && needs_copy_before_write(pool);
    return (grow > 0 ? grow : 0) + (cow ? 1 : 0);
}

Result<AppendResult> BlockTable::append_slots(BlockPool& pool, int64_t k) {
    const int64_t need = blocks_needed(pool, k);
    if (need < 0) {
        return Status::invalid_argument(
            "append_slots: k must be >= 0 and the token count must fit "
            "in int64, got k = " +
            std::to_string(k));
    }
    if (need > pool.num_available()) {
        return Status::resource_exhausted("append_slots: need " + std::to_string(need) +
                                          " blocks, only " + std::to_string(pool.num_available()) +
                                          " available");
    }
    AppendResult out;
    if (k > 0 && needs_copy_before_write(pool)) {
        ULIE_ASSIGN_OR_RETURN(const std::vector<BlockId> fresh, pool.allocate(1));
        const BlockId old = blocks_.back();
        ULIE_RETURN_IF_ERROR(pool.dec_ref(old));  // ref > 1, so it stays in use elsewhere
        blocks_.back() = fresh.front();
        out.copy = BlockCopy{.src = old, .dst = fresh.front()};
        out.copied_index = static_cast<int32_t>(blocks_.size() - 1);
    }
    const int64_t grow = need - (out.copy.has_value() ? 1 : 0);
    ULIE_ASSIGN_OR_RETURN(out.new_blocks, pool.allocate(static_cast<int32_t>(grow)));
    blocks_.insert(blocks_.end(), out.new_blocks.begin(), out.new_blocks.end());
    num_tokens_ += k;
    return out;
}

Result<BlockTable> BlockTable::adopt(BlockPool& pool, std::span<const BlockId> blocks) {
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (Status s = pool.inc_ref(blocks[i]); !s.ok()) {
            for (size_t j = 0; j < i; ++j) {
                (void)pool.dec_ref(blocks[j]);  // undo; these refs were just taken
            }
            return s;
        }
    }
    BlockTable t;
    t.blocks_.assign(blocks.begin(), blocks.end());
    t.num_tokens_ = static_cast<int64_t>(blocks.size()) * pool.block_size();
    return t;
}

Result<BlockTable> BlockTable::fork(BlockPool& pool) const {
    for (size_t i = 0; i < blocks_.size(); ++i) {
        if (blocks_[i] == kNullBlock) {
            continue;  // freed by a sliding window: nothing to share
        }
        if (Status s = pool.inc_ref(blocks_[i]); !s.ok()) {
            for (size_t j = 0; j < i; ++j) {
                if (blocks_[j] != kNullBlock) {
                    (void)pool.dec_ref(blocks_[j]);  // undo; these refs were just taken
                }
            }
            return s;
        }
    }
    BlockTable child;
    child.blocks_ = blocks_;
    child.num_tokens_ = num_tokens_;
    return child;
}

Result<std::vector<int32_t>> BlockTable::release_before(BlockPool& pool, int64_t n_blocks) {
    // A partly filled last block takes the next write, so it must stay.
    const bool last_partial = num_tokens_ % pool.block_size() != 0;
    const auto limit = static_cast<int64_t>(blocks_.size()) - (last_partial ? 1 : 0);
    if (n_blocks < 0 || n_blocks > limit) {
        return Status::invalid_argument(
            "release_before: " + std::to_string(n_blocks) + " blocks of a table of " +
            std::to_string(blocks_.size()) +
            (last_partial ? " (its partly filled last block stays)" : ""));
    }
    std::vector<int32_t> freed;
    for (int64_t i = 0; i < n_blocks; ++i) {
        BlockId& b = blocks_[static_cast<size_t>(i)];
        if (b == kNullBlock) {
            continue;
        }
        ULIE_RETURN_IF_ERROR(pool.dec_ref(b));
        b = kNullBlock;
        freed.push_back(static_cast<int32_t>(i));
    }
    return freed;
}

Status BlockTable::release(BlockPool& pool) {
    Status first;
    for (const BlockId b : std::views::reverse(blocks_)) {
        if (b == kNullBlock) {
            continue;  // already given back by release_before
        }
        if (Status s = pool.dec_ref(b); !s.ok() && first.ok()) {
            first = std::move(s);
        }
    }
    blocks_.clear();
    num_tokens_ = 0;
    return first;
}

}  // namespace ulie::kv
