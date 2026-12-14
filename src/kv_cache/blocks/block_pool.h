// SPDX-License-Identifier: Apache-2.0
// kv_cache/blocks/block_pool.h: BlockPool, the fixed set of KV blocks with ref counts and LRU
// lists.
#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "kv_cache/blocks/block_list.h"
#include "kv_cache/hashing/block_hash.h"
#include "kv_cache/kv_types.h"
#include "ulie/status.h"

// The pool is bookkeeping only. The backend makes one KV allocation at start-up and lays bytes out
// inside each block as its kv_layout() says (D30); the pool hands out ids 0..num_blocks-1 and never
// computes a byte offset.
//
// Every block is in exactly one state:
//   kFree       ref 0, no key, on the free list.
//   kUsed       ref >= 1, on no list. May carry a key (a full block registered for prefix reuse).
//   kEvictable  ref 0, has a key, on the evictable list: its KV is still valid and a prefix hit can
//               revive it (inc_ref), until allocate() evicts it.
// Invariant: num_free() + num_used() + num_evictable() == num_blocks().

namespace ulie::kv {

inline constexpr int32_t kDefaultBlockSize = 16;  // FR-K03; a setting
inline constexpr int32_t kMaxBlockSize = 1 << 16;
// Ids and CSR offsets are int32 (FR-K09); one id short of the limit keeps n + 1 representable.
inline constexpr int32_t kMaxBlocks = std::numeric_limits<int32_t>::max() - 1;

struct BlockPoolConfig {
    int32_t num_blocks = 0;
    int32_t block_size = kDefaultBlockSize;  // tokens per block
};

enum class BlockState : uint8_t { kFree, kUsed, kEvictable };

class BlockPool {
public:
    // num_blocks in [1, kMaxBlocks], block_size in [1, kMaxBlockSize].
    static Result<BlockPool> create(const BlockPoolConfig& config);

    // Blocks that fit in a memory budget (FR-K04): budget_bytes / bytes_per_block, capped at
    // kMaxBlocks. bytes_per_block comes from the backend's kv_layout(). A budget that holds no
    // block is kResourceExhausted.
    static Result<int32_t> num_blocks_for_budget(uint64_t budget_bytes, uint64_t bytes_per_block);

    [[nodiscard]] int32_t num_blocks() const noexcept { return num_blocks_; }

    [[nodiscard]] int32_t block_size() const noexcept { return block_size_; }

    [[nodiscard]] int32_t num_free() const noexcept { return free_.size(); }

    [[nodiscard]] int32_t num_evictable() const noexcept { return evictable_.size(); }

    [[nodiscard]] int32_t num_used() const noexcept { return num_used_; }

    // Blocks allocate() can hand out: free plus evictable.
    [[nodiscard]] int32_t num_available() const noexcept { return num_free() + num_evictable(); }

    // Used blocks over all blocks, in [0, 1].
    [[nodiscard]] double usage() const noexcept;

    // n blocks with ref count 1, or kResourceExhausted with nothing changed (all or nothing).
    // Takes free blocks first (oldest first), then evicts cached blocks in LRU order.
    Result<std::vector<BlockId>> allocate(int32_t n);

    // One more holder. A used block gains a ref; an evictable block is revived (ref 1). A free
    // block or a bad id is an error, never undefined behaviour.
    Status inc_ref(BlockId b);

    // One fewer holder. At ref 0 a block with a key goes to the evictable tail; one without a key
    // is wiped to the free tail. A block that already has ref 0 (double free) is kInternal.
    Status dec_ref(BlockId b);

    [[nodiscard]] Result<int32_t> ref_count(BlockId b) const;
    [[nodiscard]] Result<BlockState> state(BlockId b) const;

    // Registers a used block as holding `key` (a full block) so a prefix lookup can find it.
    // kAlreadyExists when another block already holds that hash; the block then stays unkeyed.
    Status set_key(BlockId b, BlockKey key);

    // The key of b, or nullptr.
    [[nodiscard]] const BlockKey* key(BlockId b) const;

    // The block registered under key.hash whose whole key equals `key`, else nullopt. A hash match
    // with different tokens, parent or extras (a collision) is a miss.
    [[nodiscard]] std::optional<BlockId> lookup(const BlockKey& key) const;

    // Checks every pool invariant; expected_refs[b] is how many block tables hold b. kInternal
    // with the first broken rule.
    [[nodiscard]] Status check_invariants(std::span<const int32_t> expected_refs) const;

    // Free and evictable ids, head (next to go) first.
    [[nodiscard]] std::vector<BlockId> free_list() const { return free_.to_vector(); }

    [[nodiscard]] std::vector<BlockId> evictable_list() const { return evictable_.to_vector(); }

private:
    BlockPool(int32_t num_blocks, int32_t block_size);

    [[nodiscard]] bool valid(BlockId b) const noexcept { return b >= 0 && b < num_blocks_; }

    void drop_key(BlockId b);

    int32_t num_blocks_;
    int32_t block_size_;
    int32_t num_used_ = 0;
    std::vector<int32_t> ref_;
    std::vector<BlockState> state_;
    std::vector<std::optional<BlockKey>> key_;
    std::unordered_map<BlockHash, BlockId> by_hash_;
    BlockList free_;
    BlockList evictable_;
};

}  // namespace ulie::kv
