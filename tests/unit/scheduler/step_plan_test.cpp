// SPDX-License-Identifier: Apache-2.0
// step_plan_test.cpp: StepPlan JSON form (the S3 trace row shape) and the plan limit check.

#include "scheduler/step_plan.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

namespace ulie::scheduler {
namespace {

TEST(StepPlan, ToJsonMatchesTheS3StepRow) {
    StepPlan p{.step_id = 7,
               .items = {{.id = 3, .num_computed = 0, .num_tokens = 5},
                         {.id = 12, .num_computed = 40, .num_tokens = 1}},
               .preempted = {9},
               .copies = {}};
    EXPECT_EQ(p.to_json(), R"({"step":7,"items":[[3,0,5],[12,40,1]],"preempted":[9]})");
    EXPECT_EQ(p.total_tokens(), 6);
    const auto j = nlohmann::json::parse(p.to_json());
    EXPECT_EQ(j["items"][1][1].get<int>(), 40);

    EXPECT_EQ(StepPlan{}.to_json(), R"({"step":0,"items":[],"preempted":[]})");
    p.copies.push_back({.src = 4, .dst = 8});
    EXPECT_EQ(p.to_json(),
              R"({"step":7,"items":[[3,0,5],[12,40,1]],"preempted":[9],"copies":[[4,8]]})");
}

TEST(StepPlan, LimitCheckCatchesEachBrokenRule) {
    const SchedulerConfig cfg{
        .max_num_batched_tokens = 8, .max_num_seqs = 2, .long_prefill_token_threshold = 6};
    const StepPlan ok{.step_id = 0,
                      .items = {{.id = 1, .num_computed = 0, .num_tokens = 6},
                                {.id = 2, .num_computed = 3, .num_tokens = 2}},
                      .preempted = {3},
                      .copies = {}};
    EXPECT_TRUE(check_plan_limits(ok, cfg).ok());

    StepPlan over = ok;
    over.items[1].num_tokens = 3;  // 9 > 8
    EXPECT_EQ(check_plan_limits(over, cfg).code(), ErrorCode::kInternal);

    StepPlan many = ok;
    many.items[0].num_tokens = 1;
    many.items.push_back({.id = 4, .num_computed = 0, .num_tokens = 1});
    EXPECT_FALSE(check_plan_limits(many, cfg).ok());

    StepPlan twice = ok;
    twice.items[1].id = 1;
    EXPECT_FALSE(check_plan_limits(twice, cfg).ok());

    StepPlan zero = ok;
    zero.items[1].num_tokens = 0;
    EXPECT_FALSE(check_plan_limits(zero, cfg).ok());

    StepPlan capped = ok;
    capped.items[0].num_tokens = 7;
    capped.items[1].num_tokens = 1;
    EXPECT_FALSE(check_plan_limits(capped, cfg).ok());

    StepPlan both = ok;
    both.preempted = {2};
    EXPECT_FALSE(check_plan_limits(both, cfg).ok());
}

}  // namespace
}  // namespace ulie::scheduler
