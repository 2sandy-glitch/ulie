// SPDX-License-Identifier: Apache-2.0
// scheduler/executor.h: Executor, the seam that runs one StepPlan and returns sampled tokens.
#pragma once

#include <utility>
#include <vector>

#include "sampler/token_logprobs.h"
#include "scheduler/request.h"
#include "scheduler/step_plan.h"
#include "ulie/status.h"

namespace ulie::kv {
class KvManager;
}  // namespace ulie::kv

namespace ulie::scheduler {

class Scheduler;

// One sampled token per request whose chunk reached the end of its known tokens this step. A
// request with choices (n > 1) that ends its prompt also gets one for each id in Request::choices,
// all from the same logits row.
struct StepResult {
    std::vector<std::pair<RequestId, TokenId>> sampled;
    // Log-probabilities (ST4): empty when no request of the step asked for them, else one entry
    // per entry of `sampled`, in the same order (left empty for requests that did not ask).
    std::vector<sampler::TokenLogprobs> logprobs{};
};

// ADR-0017 seam: the scheduler emits a StepPlan, an Executor runs it. The engine's model runner
// (T15) is one; FakeExecutor is the test one. Called on the engine thread between
// Scheduler::schedule and Scheduler::update, so the requests and block tables it reads are the
// ones the plan was made against.
class Executor {
public:
    Executor() = default;
    Executor(const Executor&) = delete;
    Executor& operator=(const Executor&) = delete;
    Executor(Executor&&) = delete;
    Executor& operator=(Executor&&) = delete;
    virtual ~Executor() = default;

    virtual Result<StepResult> execute(const StepPlan& plan, const Scheduler& scheduler,
                                       const kv::KvManager& kv) = 0;
};

}  // namespace ulie::scheduler
