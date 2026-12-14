// SPDX-License-Identifier: Apache-2.0
// block_pool.cpp: the block pool (see block_pool.h for the states and rules).

#include "kv_cache/blocks/block_pool.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>

namespace ulie::kv {
namespace {

std::string id_str(BlockId b) {
    return "block " + std::to_string(b);
}

}  // namespace

BlockPool::BlockPool(int32_t num_blocks, int32_t block_size)
    : num_blocks_(num_blocks),
      block_size_(block_size),
      ref_(static_cast<size_t>(num_blocks), 0),
      state_(static_cast<size_t>(num_blocks), BlockState::kFree),
      key_(static_cast<size_t>(num_blocks)),
      free_(num_blocks),
      evictable_(num_blocks) {
    for (BlockId b = 0; b < num_blocks; ++b) {
        free_.push_back(b);
    }
}

Result<BlockPool> BlockPool::create(const BlockPoolConfig& config) {
    if (config.num_blocks < 1 || config.num_blocks > kMaxBlocks) {
        return Status::invalid_argument("num_blocks must be in [1, " + std::to_string(kMaxBlocks) +
                                        "], got " + std::to_string(config.num_blocks));
    }
    if (config.block_size < 1 || config.block_size > kMaxBlockSize) {
        return Status::invalid_argument("block_size must be in [1, " +
                                        std::to_string(kMaxBlockSize) + "], got " +
                                        std::to_string(config.block_size));
    }
    return BlockPool(config.num_blocks, config.block_size);
}

Result<int32_t> BlockPool::num_blocks_for_budget(uint64_t budget_bytes, uint64_t bytes_per_block) {
    if (bytes_per_block == 0) {
        return Status::invalid_argument("bytes_per_block must be positive");
    }
    const uint64_t n = budget_bytes / bytes_per_block;
    if (n == 0) {
        return Status::resource_exhausted(
            "KV budget of " + std::to_string(budget_bytes) + " bytes holds no block of " +
            std::to_string(bytes_per_block) + " bytes; lower the block size or free memory");
    }
    return static_cast<int32_t>(std::min<uint64_t>(n, static_cast<uint64_t>(kMaxBlocks)));
}

double BlockPool::usage() const noexcept {
    return static_cast<double>(num_used_) / static_cast<double>(num_blocks_);
}

Result<std::vector<BlockId>> BlockPool::allocate(int32_t n) {
    if (n < 0) {
        return Status::invalid_argument("allocate: n must be >= 0, got " + std::to_string(n));
    }
    if (n > num_available()) {
        return Status::resource_exhausted("allocate: need " + std::to_string(n) + " blocks, only " +
                                          std::to_string(num_available()) + " available");
    }
    std::vector<BlockId> out;
    out.reserve(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        BlockId b = kNullBlock;
        if (!free_.empty()) {
            b = free_.pop_front();
        } else {
            b = evictable_.pop_front();
            drop_key(b);
        }
        const auto i_b = static_cast<size_t>(b);
        ref_[i_b] = 1;
        state_[i_b] = BlockState::kUsed;
        ++num_used_;
        out.push_back(b);
    }
    return out;
}

Status BlockPool::inc_ref(BlockId b) {
    if (!valid(b)) {
        return Status::invalid_argument("inc_ref: no " + id_str(b));
    }
    const auto i = static_cast<size_t>(b);
    switch (state_[i]) {
        case BlockState::kFree:
            return Status::internal("inc_ref: " + id_str(b) + " is free");
        case BlockState::kEvictable:
            evictable_.remove(b);
            state_[i] = BlockState::kUsed;
            ref_[i] = 1;
            ++num_used_;
            return {};
        case BlockState::kUsed:
            if (ref_[i] == std::numeric_limits<int32_t>::max()) {
                return Status::out_of_range("inc_ref: ref count of " + id_str(b) + " overflows");
            }
            ++ref_[i];
            return {};
    }
    return Status::internal("inc_ref: bad state");
}

Status BlockPool::dec_ref(BlockId b) {
    if (!valid(b)) {
        return Status::invalid_argument("dec_ref: no " + id_str(b));
    }
    const auto i = static_cast<size_t>(b);
    if (state_[i] != BlockState::kUsed || ref_[i] <= 0) {
        return Status::internal("dec_ref: ref count underflow on " + id_str(b) + " (double free)");
    }
    if (--ref_[i] > 0) {
        return {};
    }
    --num_used_;
    if (key_[i].has_value()) {
        state_[i] = BlockState::kEvictable;
        evictable_.push_back(b);
    } else {
        state_[i] = BlockState::kFree;
        free_.push_back(b);
    }
    return {};
}

Result<int32_t> BlockPool::ref_count(BlockId b) const {
    if (!valid(b)) {
        return Status::invalid_argument("ref_count: no " + id_str(b));
    }
    return ref_[static_cast<size_t>(b)];
}

Result<BlockState> BlockPool::state(BlockId b) const {
    if (!valid(b)) {
        return Status::invalid_argument("state: no " + id_str(b));
    }
    return state_[static_cast<size_t>(b)];
}

Status BlockPool::set_key(BlockId b, BlockKey key) {
    if (!valid(b)) {
        return Status::invalid_argument("set_key: no " + id_str(b));
    }
    const auto i = static_cast<size_t>(b);
    if (state_[i] != BlockState::kUsed) {
        return Status::invalid_argument("set_key: " + id_str(b) + " is not in use");
    }
    if (key.tokens.size() != static_cast<size_t>(block_size_)) {
        return Status::invalid_argument("set_key: only a full block (" +
                                        std::to_string(block_size_) + " tokens) can be keyed");
    }
    if (const auto it = by_hash_.find(key.hash); it != by_hash_.end() && it->second != b) {
        return Status::already_exists("set_key: hash already held by " + id_str(it->second));
    }
    drop_key(b);
    by_hash_.emplace(key.hash, b);
    key_[i] = std::move(key);
    return {};
}

const BlockKey* BlockPool::key(BlockId b) const {
    if (!valid(b)) {
        return nullptr;
    }
    const auto& k = key_[static_cast<size_t>(b)];
    return k.has_value() ? &*k : nullptr;
}

std::optional<BlockId> BlockPool::lookup(const BlockKey& key) const {
    const auto it = by_hash_.find(key.hash);
    if (it == by_hash_.end()) {
        return std::nullopt;
    }
    const BlockKey* held = this->key(it->second);
    if (held == nullptr || *held != key) {
        return std::nullopt;  // a hash collision: a miss, never a wrong block
    }
    return it->second;
}

void BlockPool::drop_key(BlockId b) {
    auto& k = key_[static_cast<size_t>(b)];
    if (k.has_value()) {
        by_hash_.erase(k->hash);
        k.reset();
    }
}

Status BlockPool::check_invariants(std::span<const int32_t> expected_refs) const {
    if (expected_refs.size() != static_cast<size_t>(num_blocks_)) {
        return Status::internal("check_invariants: expected_refs has the wrong size");
    }
    if (num_free() + num_used() + num_evictable() != num_blocks_) {
        return Status::internal("free + used + evictable != total");
    }
    std::vector<uint8_t> seen(static_cast<size_t>(num_blocks_), 0);
    auto walk = [&](const std::vector<BlockId>& ids, int32_t size, BlockState want,
                    const char* name) -> Status {
        if (std::cmp_not_equal(ids.size(), size)) {
            return Status::internal(std::string(name) + " list length differs from its size");
        }
        for (const BlockId b : ids) {
            if (!valid(b) || seen[static_cast<size_t>(b)] != 0) {
                return Status::internal(id_str(b) + " is on a list twice or is invalid");
            }
            seen[static_cast<size_t>(b)] = 1;
            if (state_[static_cast<size_t>(b)] != want) {
                return Status::internal(id_str(b) + " on the " + name + " list has another state");
            }
        }
        return {};
    };
    ULIE_RETURN_IF_ERROR(walk(free_.to_vector(), free_.size(), BlockState::kFree, "free"));
    ULIE_RETURN_IF_ERROR(
        walk(evictable_.to_vector(), evictable_.size(), BlockState::kEvictable, "evictable"));
    int32_t used = 0;
    size_t keyed = 0;
    for (BlockId b = 0; b < num_blocks_; ++b) {
        const auto i = static_cast<size_t>(b);
        const bool has_key = key_[i].has_value();
        keyed += has_key ? 1 : 0;
        if (ref_[i] != expected_refs[i]) {
            return Status::internal(id_str(b) + " has ref " + std::to_string(ref_[i]) + " but " +
                                    std::to_string(expected_refs[i]) + " tables hold it");
        }
        switch (state_[i]) {
            case BlockState::kFree:
                if (ref_[i] != 0 || has_key) {
                    return Status::internal(id_str(b) + " is free with a ref or a key");
                }
                break;
            case BlockState::kEvictable:
                if (ref_[i] != 0 || !has_key) {
                    return Status::internal(id_str(b) + " is evictable with a ref or no key");
                }
                break;
            case BlockState::kUsed:
                ++used;
                if (ref_[i] < 1 || seen[i] != 0) {
                    return Status::internal(id_str(b) + " is used with ref < 1 or on a list");
                }
                break;
        }
        if (const auto& k = key_[i]; k.has_value()) {
            const auto it = by_hash_.find(k->hash);
            if (it == by_hash_.end() || it->second != b) {
                return Status::internal(id_str(b) + " has a key missing from the hash map");
            }
        }
    }
    if (used != num_used_ || keyed != by_hash_.size()) {
        return Status::internal("used count or hash map size is out of step");
    }
    return {};
}

}  // namespace ulie::kv
