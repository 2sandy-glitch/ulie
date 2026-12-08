// SPDX-License-Identifier: Apache-2.0
// engine_driver.h: test-only engine loop (spike S3's run_engine): arrivals, schedule, execute,
// update, with the plan limits and the scheduler + KV invariants checked after every step.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "kv_cache/kv_manager.h"
#include "scheduler/executor.h"
#include "scheduler/scheduler.h"
#include "scheduler/step_plan.h"
#include "ulie/status.h"

namespace ulie::scheduler::testing {

struct TimedRequest {
    Request request;
    int64_t arrival_step = 0;  // added at the start of this engine-loop step
};

struct DriverStep {
    int64_t engine_step = 0;  // loop clock (idle steps count), as S3's "engine_step"
    StepPlan plan;
    std::vector<RequestId> finished;  // finished by this step's update, in plan order
};

struct DriverRun {
    Status status;  // first failure: bad plan, deadlock, broken invariant, leaked block
    std::vector<DriverStep> steps;
    std::vector<Request> finished;  // sorted by id
    uint64_t preemptions = 0;
};

inline DriverRun run_engine(const SchedulerConfig& config, const kv::BlockPoolConfig& pool,
                            std::vector<TimedRequest> requests, Executor& executor,
                            bool check_invariants = true) {
    DriverRun run;
    auto kv_or = kv::KvManager::create(pool);
    if (!kv_or.ok()) {
        run.status = kv_or.status();
        return run;
    }
    auto kv = std::make_unique<kv::KvManager>(std::move(kv_or).value());
    auto sched_or = Scheduler::create(config, *kv);
    if (!sched_or.ok()) {
        run.status = sched_or.status();
        return run;
    }
    Scheduler sched = std::move(sched_or).value();
    std::ranges::stable_sort(requests, [](const TimedRequest& a, const TimedRequest& b) {
        return a.arrival_step != b.arrival_step ? a.arrival_step < b.arrival_step
                                                : a.request.id < b.request.id;
    });
    size_t next = 0;
    const auto fail = [&](const std::string& where, const Status& s) {
        run.status = Status(s.code(), where + ": " + std::string(s.message()));
    };
    for (int64_t step = 0; next < requests.size() || sched.has_work(); ++step) {
        while (next < requests.size() && requests[next].arrival_step <= step) {
            if (Status s = sched.add(std::move(requests[next].request)); !s.ok()) {
                fail("add", s);
                return run;
            }
            ++next;
        }
        if (!sched.has_work()) {
            continue;
        }
        const std::string where = "engine step " + std::to_string(step);
        auto plan = sched.schedule();
        if (!plan.ok()) {
            fail(where, plan.status());
            return run;
        }
        if (plan->items.empty()) {
            run.status = Status::internal(where + ": nothing scheduled; deadlock");
            return run;
        }
        if (Status s = check_plan_limits(*plan, config); !s.ok()) {
            fail(where, s);
            return run;
        }
        auto result = executor.execute(*plan, sched, *kv);
        if (!result.ok()) {
            fail(where, result.status());
            return run;
        }
        auto done = sched.update(*plan, *result);
        if (!done.ok()) {
            fail(where, done.status());
            return run;
        }
        if (check_invariants) {
            if (Status s = sched.check_invariants(); !s.ok()) {
                fail(where, s);
                return run;
            }
        }
        DriverStep rec{.engine_step = step, .plan = std::move(plan).value(), .finished = {}};
        for (Request& r : *done) {
            rec.finished.push_back(r.id);
            run.finished.push_back(std::move(r));
        }
        run.steps.push_back(std::move(rec));
    }
    // No block may still be in use. With prefix caching, freed blocks may stay cached
    // (evictable); without it every block is free again, so this is the same check as before.
    if (kv->pool().num_used() != 0 || kv->pool().num_available() != pool.num_blocks ||
        kv->num_requests() != 0) {
        run.status = Status::internal("blocks leaked at the end");
    }
    run.preemptions = sched.num_preemptions();
    std::ranges::sort(run.finished, {}, &Request::id);
    return run;
}

}  // namespace ulie::scheduler::testing
