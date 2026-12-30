// SPDX-License-Identifier: Apache-2.0
// kv_manager.cpp: scheduler-facing KV bookkeeping with staged diffs.

#include "kv_cache/kv_manager.h"

#include <algorithm>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>

namespace ulie::kv {
namespace {

std::string req_str(RequestId r) {
    return "request " + std::to_string(r);
}

}  // namespace

Result<KvManager> KvManager::create(const BlockPoolConfig& config) {
    ULIE_ASSIGN_OR_RETURN(BlockPool pool, BlockPool::create(config));
    return KvManager(std::move(pool));
}

bool KvManager::can_allocate(RequestId request, int64_t k) const {
    const BlockTable empty_table;
    const BlockTable* t = table(request);
    const int64_t need = (t != nullptr ? *t : empty_table).blocks_needed(pool_, k);
    return need >= 0 && need <= pool_.num_available();
}

Result<std::vector<BlockCopy>> KvManager::allocate_slots(RequestId request, int64_t k) {
    const auto it = tables_.find(request);
    const bool is_new = it == tables_.end();
    BlockTable scratch;
    BlockTable& t = is_new ? scratch : it->second;
    const auto start = static_cast<int32_t>(t.blocks().size());
    ULIE_ASSIGN_OR_RETURN(AppendResult r, t.append_slots(pool_, k));
    if (is_new) {
        diffs_.push_back({DiffOp::kCreate, request, -1, kNullBlock});
        tables_.emplace(request, std::move(scratch));
    }
    std::vector<BlockCopy> copies;
    if (r.copy.has_value()) {
        diffs_.push_back({DiffOp::kReplace, request, r.copied_index, r.copy->dst});
        copies.push_back(*r.copy);
    }
    for (size_t i = 0; i < r.new_blocks.size(); ++i) {
        diffs_.push_back(
            {DiffOp::kAppend, request, start + static_cast<int32_t>(i), r.new_blocks[i]});
    }
    return copies;
}

Status KvManager::free(RequestId request) {
    const auto it = tables_.find(request);
    if (it == tables_.end()) {
        return Status::not_found("free: unknown " + req_str(request) + " (already freed?)");
    }
    Status s = it->second.release(pool_);
    tables_.erase(it);
    registered_.erase(request);
    diffs_.push_back({DiffOp::kDrop, request, -1, kNullBlock});
    return s;
}

Status KvManager::fork(RequestId parent, RequestId child) {
    const auto it = tables_.find(parent);
    if (it == tables_.end()) {
        return Status::not_found("fork: unknown parent " + req_str(parent));
    }
    if (tables_.contains(child)) {
        return Status::already_exists("fork: child " + req_str(child) + " exists");
    }
    ULIE_ASSIGN_OR_RETURN(BlockTable copy, it->second.fork(pool_));
    diffs_.push_back({DiffOp::kCreate, child, -1, kNullBlock});
    for (size_t i = 0; i < copy.blocks().size(); ++i) {
        diffs_.push_back({DiffOp::kAppend, child, static_cast<int32_t>(i), copy.blocks()[i]});
    }
    tables_.emplace(child, std::move(copy));
    if (const auto keyed = registered_.find(parent); keyed != registered_.end()) {
        registered_[child] = keyed->second;  // the shared full blocks carry their keys already
    }
    return {};
}

Result<int64_t> KvManager::free_outside_window(RequestId request, int64_t window) {
    const auto it = tables_.find(request);
    if (it == tables_.end()) {
        return Status::not_found("free_outside_window: unknown " + req_str(request));
    }
    if (window < 0) {
        return Status::invalid_argument("free_outside_window: negative window");
    }
    const int64_t tokens = it->second.num_tokens();
    if (window == 0 || tokens < window) {
        return int64_t{0};
    }
    const int64_t first_key = tokens + 1 - window;  // of the next query, at position `tokens`
    // Whole blocks before first_key. The block holding first_key stays; when first_key is the
    // next position itself (window 1) and starts a block, that block is not allocated yet.
    const int64_t n_blocks = first_key / pool_.block_size();
    ULIE_ASSIGN_OR_RETURN(const std::vector<int32_t> freed,
                          it->second.release_before(pool_, n_blocks));
    for (const int32_t index : freed) {
        diffs_.push_back({DiffOp::kReplace, request, index, kNullBlock});
    }
    return static_cast<int64_t>(freed.size());
}

Status KvManager::register_full_blocks(RequestId request, std::span<const int32_t> tokens,
                                       const BlockHashExtras& extras) {
    const BlockTable* t = table(request);
    if (t == nullptr) {
        return Status::not_found("register_full_blocks: unknown " + req_str(request));
    }
    if (static_cast<int64_t>(tokens.size()) > t->num_tokens()) {
        return Status::invalid_argument("register_full_blocks: more tokens than " +
                                        req_str(request) + " has slots for");
    }
    const auto bs = static_cast<size_t>(pool_.block_size());
    Registered& done = registered_[request];
    for (size_t i = done.blocks; (i + 1) * bs <= tokens.size(); ++i) {
        BlockKey key = make_block_key(done.parent, tokens.subspan(i * bs, bs), extras);
        const BlockHash hash = key.hash;
        const BlockId b = t->blocks()[i];
        // A block freed by a sliding window (kNullBlock) gets no key, but the chain goes on: the
        // hash is of the tokens, not of the block.
        const BlockKey* held = b == kNullBlock ? nullptr : pool_.key(b);
        if (b != kNullBlock && (held == nullptr || *held != key)) {
            if (Status s = pool_.set_key(b, std::move(key));
                !s.ok() && s.code() != ErrorCode::kAlreadyExists) {
                return s;  // kAlreadyExists: another block caches this content; b stays unkeyed
            }
        }
        done.blocks = i + 1;
        done.parent = hash;
    }
    return {};
}

Result<int64_t> KvManager::attach_prefix(RequestId request, std::span<const int32_t> tokens,
                                         const BlockHashExtras& extras, int64_t max_tokens) {
    if (tables_.contains(request)) {
        return Status::already_exists("attach_prefix: " + req_str(request) + " has a table");
    }
    const auto bs = static_cast<size_t>(pool_.block_size());
    const size_t limit =
        max_tokens > 0 ? std::min(tokens.size(), static_cast<size_t>(max_tokens)) : size_t{0};
    std::vector<BlockId> hit;
    BlockHash parent = kRootParent;
    for (size_t start = 0; start + bs <= limit; start += bs) {
        const BlockKey key = make_block_key(parent, tokens.subspan(start, bs), extras);
        const std::optional<BlockId> b = pool_.lookup(key);
        if (!b.has_value()) {
            break;
        }
        hit.push_back(*b);
        parent = key.hash;
    }
    if (hit.empty()) {
        return int64_t{0};
    }
    ULIE_ASSIGN_OR_RETURN(BlockTable t, BlockTable::adopt(pool_, hit));
    diffs_.push_back({DiffOp::kCreate, request, -1, kNullBlock});
    for (size_t i = 0; i < hit.size(); ++i) {
        diffs_.push_back({DiffOp::kAppend, request, static_cast<int32_t>(i), hit[i]});
    }
    const int64_t attached = t.num_tokens();
    tables_.emplace(request, std::move(t));
    registered_[request] = {.blocks = hit.size(), .parent = parent};
    return attached;
}

int64_t KvManager::prefix_hit(std::span<const int32_t> tokens,
                              const BlockHashExtras& extras) const {
    const auto bs = static_cast<size_t>(pool_.block_size());
    BlockHash parent = kRootParent;
    int64_t hit = 0;
    for (size_t start = 0; start + bs <= tokens.size(); start += bs) {
        const BlockKey key = make_block_key(parent, tokens.subspan(start, bs), extras);
        if (!pool_.lookup(key).has_value()) {
            break;
        }
        parent = key.hash;
        hit += static_cast<int64_t>(bs);
    }
    return hit;
}

std::vector<BlockTableDiff> KvManager::take_diffs() {
    return std::exchange(diffs_, {});
}

Result<CsrPageTable> KvManager::export_csr(std::span<const RequestId> batch) const {
    std::vector<const BlockTable*> tables;
    tables.reserve(batch.size());
    for (const RequestId r : batch) {
        const BlockTable* t = table(r);
        if (t == nullptr) {
            return Status::not_found("export_csr: unknown " + req_str(r));
        }
        tables.push_back(t);
    }
    return build_csr(tables, pool_.block_size());
}

const BlockTable* KvManager::table(RequestId request) const {
    const auto it = tables_.find(request);
    return it == tables_.end() ? nullptr : &it->second;
}

PageTableMirror KvManager::snapshot() const {
    PageTableMirror out;
    for (const auto& [id, t] : tables_) {
        out.emplace(id, t.blocks());
    }
    return out;
}

Status KvManager::check_invariants() const {
    std::vector<int32_t> holders(static_cast<size_t>(pool_.num_blocks()), 0);
    const int64_t bs = pool_.block_size();
    for (const auto& [id, t] : tables_) {
        const int64_t tokens = t.num_tokens();
        const int64_t want = (tokens / bs) + (tokens % bs != 0 ? 1 : 0);
        if (std::cmp_not_equal(want, t.blocks().size())) {
            return Status::internal(req_str(id) + " has " + std::to_string(t.blocks().size()) +
                                    " blocks for " + std::to_string(tokens) + " tokens");
        }
        std::unordered_set<BlockId> mine;
        bool seen_real = false;
        for (const BlockId b : t.blocks()) {
            if (b == kNullBlock && !seen_real) {
                continue;  // freed by a sliding window: allowed only as a prefix
            }
            seen_real = true;
            if (b < 0 || b >= pool_.num_blocks() || !mine.insert(b).second) {
                return Status::internal(req_str(id) + " holds block " + std::to_string(b) +
                                        " twice or out of range");
            }
            ++holders[static_cast<size_t>(b)];
        }
    }
    return pool_.check_invariants(holders);
}

}  // namespace ulie::kv
