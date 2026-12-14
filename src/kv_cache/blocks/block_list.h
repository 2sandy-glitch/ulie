// SPDX-License-Identifier: Apache-2.0
// kv_cache/blocks/block_list.h: BlockList, an intrusive doubly linked FIFO of block ids.
#pragma once

#include <cstdint>
#include <vector>

#include "kv_cache/kv_types.h"

// The pool keeps two of these: the free list and the evictable (cached, ref count 0) list. Both
// are LRU: blocks join at the tail and leave from the head, and a cached block that is reused
// leaves from the middle in O(1), which is why the links are intrusive arrays and not a deque.
// The list does not check membership; BlockPool tracks which list a block is on.

namespace ulie::kv {

class BlockList {
public:
    explicit BlockList(int32_t capacity);

    [[nodiscard]] int32_t size() const noexcept { return size_; }

    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] BlockId front() const noexcept { return head_; }

    void push_back(BlockId b);
    BlockId pop_front();
    void remove(BlockId b);

    // Ids from head to tail (for invariant checks and tests).
    [[nodiscard]] std::vector<BlockId> to_vector() const;

private:
    std::vector<BlockId> prev_;
    std::vector<BlockId> next_;
    BlockId head_ = kNullBlock;
    BlockId tail_ = kNullBlock;
    int32_t size_ = 0;
};

}  // namespace ulie::kv
