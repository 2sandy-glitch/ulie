// SPDX-License-Identifier: Apache-2.0
// block_list.cpp: intrusive doubly linked FIFO of block ids.

#include "kv_cache/blocks/block_list.h"

#include <cstddef>

namespace ulie::kv {

BlockList::BlockList(int32_t capacity)
    : prev_(static_cast<size_t>(capacity), kNullBlock),
      next_(static_cast<size_t>(capacity), kNullBlock) {
}

void BlockList::push_back(BlockId b) {
    const auto i = static_cast<size_t>(b);
    prev_[i] = tail_;
    next_[i] = kNullBlock;
    if (tail_ == kNullBlock) {
        head_ = b;
    } else {
        next_[static_cast<size_t>(tail_)] = b;
    }
    tail_ = b;
    ++size_;
}

BlockId BlockList::pop_front() {
    const BlockId b = head_;
    remove(b);
    return b;
}

void BlockList::remove(BlockId b) {
    const auto i = static_cast<size_t>(b);
    const BlockId p = prev_[i];
    const BlockId n = next_[i];
    if (p == kNullBlock) {
        head_ = n;
    } else {
        next_[static_cast<size_t>(p)] = n;
    }
    if (n == kNullBlock) {
        tail_ = p;
    } else {
        prev_[static_cast<size_t>(n)] = p;
    }
    prev_[i] = kNullBlock;
    next_[i] = kNullBlock;
    --size_;
}

std::vector<BlockId> BlockList::to_vector() const {
    std::vector<BlockId> out;
    out.reserve(static_cast<size_t>(size_));
    for (BlockId b = head_; b != kNullBlock; b = next_[static_cast<size_t>(b)]) {
        out.push_back(b);
        if (out.size() > prev_.size()) {
            break;  // a cycle: the invariant checker reports the size mismatch
        }
    }
    return out;
}

}  // namespace ulie::kv
