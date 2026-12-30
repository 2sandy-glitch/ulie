// SPDX-License-Identifier: Apache-2.0
// fake_executor.cpp: FakeExecutor, spike S3's FakeRunner in C++.

#include "scheduler/fake_executor.h"

#include <algorithm>
#include <cstddef>
#include <string>

#include "kv_cache/kv_manager.h"
#include "scheduler/crc32.h"
#include "scheduler/scheduler.h"

namespace ulie::scheduler {

TokenId fake_next_token(std::span<const TokenId> prefix, int32_t vocab) {
    std::string data;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (i != 0) {
            data += ',';
        }
        data += std::to_string(prefix[i]);
    }
    return static_cast<TokenId>(crc32(data) % static_cast<uint32_t>(vocab));
}

std::vector<TokenId> fake_reference(std::span<const TokenId> prompt, int64_t max_new, int32_t vocab,
                                    int32_t choice) {
    std::vector<TokenId> seq(prompt.begin(), prompt.end());
    std::vector<TokenId> out;
    for (int64_t i = 0; i < max_new; ++i) {
        const TokenId t = (fake_next_token(seq, vocab) + (i == 0 ? choice : 0)) % vocab;
        out.push_back(t);
        seq.push_back(t);
    }
    return out;
}

Result<StepResult> FakeExecutor::execute(const StepPlan& plan, const Scheduler& scheduler,
                                         const kv::KvManager& kv) {
    if (vocab_ < 1) {
        return Status::invalid_argument("FakeExecutor: vocab must be >= 1");
    }
    const int64_t bs = kv.pool().block_size();
    const auto slots = static_cast<size_t>(kv.pool().num_blocks()) * static_cast<size_t>(bs);
    if (pool_.size() != slots) {
        pool_.assign(slots, -1);
    }
    for (const kv::BlockCopy& c : plan.copies) {
        const auto block = static_cast<size_t>(bs);
        std::copy_n(pool_.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(c.src) * block), bs,
                    pool_.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(c.dst) * block));
    }
    StepResult result;
    for (const ScheduledItem& it : plan.items) {
        const Request* req = scheduler.find(it.id);
        const kv::BlockTable* table = kv.table(it.id);
        if (req == nullptr || table == nullptr) {
            return Status::invalid_argument("FakeExecutor: request " + std::to_string(it.id) +
                                            " has no request state or block table");
        }
        const int64_t end = it.num_computed + it.num_tokens;
        if (end > table->num_tokens() || end > req->num_tokens()) {
            return Status::internal("FakeExecutor: request " + std::to_string(it.id) +
                                    " computes past its reserved slots or tokens");
        }
        const auto slot = [&](int64_t p) {
            return (static_cast<size_t>(table->blocks()[static_cast<size_t>(p / bs)]) *
                    static_cast<size_t>(bs)) +
                   static_cast<size_t>(p % bs);
        };
        for (int64_t p = it.num_computed; p < end; ++p) {
            pool_[slot(p)] = req->token_at(p);
        }
        if (end == req->num_tokens()) {
            std::vector<TokenId> prefix;
            prefix.reserve(static_cast<size_t>(end));
            for (int64_t p = 0; p < end; ++p) {
                prefix.push_back(pool_[slot(p)]);
            }
            const TokenId first = fake_next_token(prefix, vocab_);
            result.sampled.emplace_back(it.id, first);
            for (size_t c = 0; c < req->choices.size(); ++c) {
                result.sampled.emplace_back(req->choices[c],
                                            (first + static_cast<TokenId>(c) + 1) % vocab_);
            }
        }
    }
    return result;
}

}  // namespace ulie::scheduler
