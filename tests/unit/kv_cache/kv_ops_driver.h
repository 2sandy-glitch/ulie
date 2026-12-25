// SPDX-License-Identifier: Apache-2.0
// kv_ops_driver.h: one random KV operation plus the full invariant check, shared by the seeded
// property test (kv_property_test.cpp) and the libFuzzer target (tests/fuzz/kv_ops_fuzz.cpp).
#pragma once

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "kv_cache/kv_manager.h"

namespace ulie::kv::testing {

// Driver state: the manager under test, a mirror rebuilt only from the staged diffs, and the
// token ids each live request holds (so prefix hits are real).
class KvOpsDriver {
public:
    static constexpr int kNumOps = 9;  // operations step() picks from

    explicit KvOpsDriver(KvManager manager) : m_(std::move(manager)) {}

    // Runs operation `op` with arguments a, b, then checks every invariant. Any broken rule is a
    // non-OK Status naming the step.
    Status step(uint8_t op, uint32_t a, uint32_t b) {
        ULIE_RETURN_IF_ERROR(run(op, a, b));
        ULIE_RETURN_IF_ERROR(m_.check_invariants());
        const BlockPool& p = m_.pool();
        if (p.num_free() + p.num_used() + p.num_evictable() != p.num_blocks()) {
            return Status::internal("free + used + evictable != total");
        }
        ULIE_RETURN_IF_ERROR(check_keys());
        ULIE_RETURN_IF_ERROR(apply_diffs(m_.take_diffs(), mirror_));
        if (mirror_ != m_.snapshot()) {
            return Status::internal("diff replay differs from the manager's tables");
        }
        std::vector<RequestId> live;
        for (const auto& [id, toks] : tokens_) {
            live.push_back(id);
        }
        const auto csr = m_.export_csr(live);
        if (!csr.ok()) {
            return csr.status();
        }
        if (csr->indptr.size() != live.size() + 1 ||
            static_cast<size_t>(csr->indptr.back()) != csr->indices.size()) {
            return Status::internal("CSR export shape is wrong");
        }
        ++steps_;
        return {};
    }

    [[nodiscard]] const KvManager& manager() const { return m_; }

    [[nodiscard]] uint64_t steps() const { return steps_; }

    [[nodiscard]] uint64_t copies() const { return copies_; }

private:
    // A keyed block must be full in every table that holds it, and its key must be exactly the
    // key of the tokens that table holds there; otherwise a prefix hit would return stale KV.
    [[nodiscard]] Status check_keys() const {
        const auto bs = static_cast<size_t>(m_.pool().block_size());
        for (const auto& [id, toks] : tokens_) {
            const BlockTable* t = m_.table(id);
            if (t == nullptr || t->num_tokens() != static_cast<int64_t>(toks.size())) {
                return Status::internal("driver and manager disagree on a request");
            }
            const std::span<const int32_t> all(toks);
            BlockHash parent = kRootParent;
            for (size_t i = 0; i < t->blocks().size(); ++i) {
                const BlockKey* held = m_.pool().key(t->blocks()[i]);
                const bool full = (i + 1) * bs <= toks.size();
                BlockKey want;
                if (full) {
                    want = make_block_key(parent, all.subspan(i * bs, bs), {});
                    parent = want.hash;
                }
                if (held != nullptr && (!full || *held != want)) {
                    return Status::internal("block " + std::to_string(t->blocks()[i]) +
                                            " carries a stale prefix key");
                }
            }
        }
        return {};
    }

    // A request picked by a; tokens_ is ordered, so the pick is deterministic.
    [[nodiscard]] RequestId pick(uint32_t a) const {
        auto it = tokens_.begin();
        std::advance(it, static_cast<long>(a % tokens_.size()));
        return it->first;
    }

    // Small alphabet so different requests share prefixes and the prefix index gets hits.
    void extend(RequestId r, int64_t k, uint32_t seed) {
        auto& t = tokens_[r];
        for (int64_t i = 0; i < k; ++i) {
            t.push_back(static_cast<int32_t>((seed + static_cast<uint32_t>(i)) % 3U));
        }
    }

    Status append(RequestId r, int64_t k, uint32_t seed, bool is_new) {
        const bool predicted = m_.can_allocate(r, k);
        const BlockPool& p = m_.pool();
        const int32_t free_before = p.num_free();
        const int32_t evictable_before = p.num_evictable();
        // FR-K19: the block that receives the first new token, if it is partly filled, must be
        // held by this request alone after the call.
        const BlockTable* before = m_.table(r);
        const int64_t bs = p.block_size();
        const bool partial_last = before != nullptr && before->num_tokens() % bs != 0;
        const size_t last_index = partial_last ? before->blocks().size() - 1 : 0;
        const auto result = m_.allocate_slots(r, k);
        if (result.ok() != predicted) {
            return Status::internal("can_allocate disagrees with allocate_slots");
        }
        if (!result.ok()) {
            if (result.status().code() != ErrorCode::kResourceExhausted ||
                p.num_free() != free_before || p.num_evictable() != evictable_before ||
                (is_new && m_.table(r) != nullptr)) {
                return Status::internal("failed allocate_slots was not all-or-nothing: " +
                                        result.status().to_string());
            }
            return {};
        }
        for (const BlockCopy& c : *result) {
            if (p.ref_count(c.dst).value_or(0) != 1 || p.ref_count(c.src).value_or(0) < 1) {
                return Status::internal("copy-on-write left a bad ref count");
            }
            ++copies_;
        }
        if (partial_last && k > 0 &&
            p.ref_count(m_.table(r)->blocks()[last_index]).value_or(0) != 1) {
            return Status::internal("a write would land in a shared block");
        }
        if (is_new) {
            tokens_[r];
        }
        extend(r, k, seed);
        return {};
    }

    Status run(uint8_t op, uint32_t a, uint32_t b) {
        switch (op % kNumOps) {
            case 0:  // new request
                return append(next_id_++, static_cast<int64_t>(a % 40U), b, true);
            case 1:  // grow a request (decode step or prefill chunk)
                if (tokens_.empty()) {
                    return {};
                }
                return append(pick(a), static_cast<int64_t>(b % 20U), a, false);
            case 2: {  // finish a request; a second free must be refused
                if (tokens_.empty()) {
                    return {};
                }
                const RequestId r = pick(a);
                ULIE_RETURN_IF_ERROR(m_.free(r));
                tokens_.erase(r);
                if (m_.free(r).code() != ErrorCode::kNotFound) {
                    return Status::internal("double free of a request was not refused");
                }
                return {};
            }
            case 3: {  // fork (n > 1 sampling, beam search)
                if (tokens_.empty()) {
                    return {};
                }
                const RequestId parent = pick(a);
                const RequestId child = next_id_++;
                ULIE_RETURN_IF_ERROR(m_.fork(parent, child));
                tokens_[child] = tokens_[parent];
                return {};
            }
            case 4: {  // key the request's full blocks for prefix reuse
                if (tokens_.empty()) {
                    return {};
                }
                const RequestId r = pick(a);
                return m_.register_full_blocks(r, tokens_[r], {});
            }
            case 5: {  // prefix lookup: same tokens hit only what is cached; another tenant never
                if (tokens_.empty()) {
                    return {};
                }
                const auto& t = tokens_[pick(a)];
                const int64_t hit = m_.prefix_hit(t, {});
                if (hit < 0 || hit > static_cast<int64_t>(t.size()) ||
                    hit % m_.pool().block_size() != 0) {
                    return Status::internal("prefix_hit out of range");
                }
                if (m_.prefix_hit(t, {.tenant_salt = b | 1U}) != 0) {
                    return Status::internal("prefix hit across tenants");
                }
                return {};
            }
            case 6: {  // bad calls must fail cleanly and change nothing
                const RequestId unknown = next_id_ + 1000;
                if (m_.free(unknown).code() != ErrorCode::kNotFound ||
                    m_.fork(unknown, next_id_ + 1001).code() != ErrorCode::kNotFound ||
                    m_.allocate_slots(unknown, -1 - static_cast<int64_t>(a % 5U)).ok()) {
                    return Status::internal("a bad call was not refused");
                }
                return {};
            }
            case 7: {  // sliding window (T37): free blocks the next query can no longer see
                if (tokens_.empty()) {
                    return {};
                }
                const RequestId r = pick(a);
                const int64_t window = 1 + static_cast<int64_t>(b % 12U);
                const int64_t used_before = m_.pool().num_used();
                ULIE_ASSIGN_OR_RETURN(const int64_t freed, m_.free_outside_window(r, window));
                const BlockTable* t = m_.table(r);
                const int64_t n = t->num_tokens();
                const int64_t gone = n >= window ? (n + 1 - window) / m_.pool().block_size() : 0;
                // Slots before `gone` are null now. Later ones may be null too: an earlier call
                // with a smaller window freed more (check_invariants keeps nulls a prefix).
                for (int64_t i = 0; i < gone; ++i) {
                    if (t->blocks()[static_cast<size_t>(i)] != kNullBlock) {
                        return Status::internal("window freeing kept a block the window lost");
                    }
                }
                if (freed < 0 || m_.pool().num_used() > used_before) {
                    return Status::internal("window freeing grew the pool");
                }
                return {};
            }
            default: {  // a burst of decode steps on every live request
                std::vector<RequestId> ids;
                for (const auto& [id, t] : tokens_) {
                    ids.push_back(id);
                }
                for (const RequestId r : ids) {
                    ULIE_RETURN_IF_ERROR(append(r, 1, a, false));
                }
                return {};
            }
        }
    }

    KvManager m_;
    PageTableMirror mirror_;
    std::map<RequestId, std::vector<int32_t>> tokens_;
    RequestId next_id_ = 1;
    uint64_t steps_ = 0;
    uint64_t copies_ = 0;
};

}  // namespace ulie::kv::testing
