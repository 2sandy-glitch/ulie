// SPDX-License-Identifier: Apache-2.0
// scheduler/fake_executor.h: FakeExecutor, a deterministic model stand-in that reads KV through
// the block tables (a port of spike S3's FakeRunner).
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "scheduler/executor.h"

// Each token's "KV" is its id, written into a flat slot pool at block * block_size + offset of the
// request's block table. The next token is crc32 of the comma-joined ids read back through the
// table, mod vocab. A wrong table (shared block, early reuse, recompute into the wrong place)
// reads a wrong prefix and gives a wrong token, so outputs check the KV bookkeeping end to end.

namespace ulie::scheduler {

// S3's next_token: crc32(",".join(str(t) for t in prefix)) % vocab.
TokenId fake_next_token(std::span<const TokenId> prefix, int32_t vocab);

// S3's reference: max_new tokens generated one at a time without any cache.
// Choice c > 0 of a request (ST3) starts from the first token + c, so the sequences differ.
std::vector<TokenId> fake_reference(std::span<const TokenId> prompt, int64_t max_new, int32_t vocab,
                                    int32_t choice = 0);

class FakeExecutor final : public Executor {
public:
    // vocab >= 1. The slot pool is sized on the first execute from the KV manager's pool.
    explicit FakeExecutor(int32_t vocab) : vocab_(vocab) {}

    Result<StepResult> execute(const StepPlan& plan, const Scheduler& scheduler,
                               const kv::KvManager& kv) override;

private:
    int32_t vocab_;
    std::vector<TokenId> pool_;  // one token id per KV slot, -1 = never written
};

}  // namespace ulie::scheduler
