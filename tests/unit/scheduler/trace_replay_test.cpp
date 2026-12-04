// SPDX-License-Identifier: Apache-2.0
// trace_replay_test.cpp: the T13 done-check. Replays spike S3's fuzzed traces
// (spikes/s3-paged-scheduler/traces/s3_seed1.jsonl, the oracle written by `run_spike.py trace`)
// through the C++ scheduler and FakeExecutor, and asserts the same plan at every step: engine
// step, request ids, num_computed, token counts and preemptions, then the same finish step, final
// outputs and preemption counts per request.

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "engine_driver.h"
#include "scheduler/fake_executor.h"

namespace ulie::scheduler {
namespace {

using nlohmann::json;

struct Trace {
    SchedulerConfig config;
    kv::BlockPoolConfig pool;
    int32_t vocab = 0;
    std::vector<testing::TimedRequest> requests;
    std::vector<json> steps;
    std::map<RequestId, json> results;
};

std::map<int, Trace> load_traces(const std::string& path) {
    std::map<int, Trace> traces;
    std::ifstream in(path);
    EXPECT_TRUE(in.good()) << "cannot open " << path;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        const json row = json::parse(line);
        Trace& t = traces[row.at("trace").get<int>()];
        const std::string kind = row.at("kind").get<std::string>();
        if (kind == "config") {
            t.config.max_num_batched_tokens = row.at("max_num_batched_tokens").get<int64_t>();
            t.config.max_num_seqs = row.at("max_num_seqs").get<int32_t>();
            t.pool.num_blocks = row.at("num_blocks").get<int32_t>();
            t.pool.block_size = row.at("block_size").get<int32_t>();
            t.vocab = row.at("fake_vocab").get<int32_t>();
        } else if (kind == "request") {
            testing::TimedRequest r;
            r.request.id = row.at("rid").get<RequestId>();
            r.request.prompt = row.at("prompt").get<std::vector<TokenId>>();
            r.request.max_new_tokens = row.at("max_new_tokens").get<int64_t>();
            r.arrival_step = row.at("arrival_step").get<int64_t>();
            t.requests.push_back(std::move(r));
        } else if (kind == "step") {
            t.steps.push_back(row);
        } else if (kind == "result") {
            t.results[row.at("rid").get<RequestId>()] = row;
        }
    }
    return traces;
}

TEST(TraceReplay, MatchesTheS3OracleStepByStep) {
    const auto traces = load_traces(std::string(ULIE_SOURCE_DIR) +
                                    "/spikes/s3-paged-scheduler/traces/s3_seed1.jsonl");
    ASSERT_EQ(traces.size(), 5U);
    size_t matched = 0;
    size_t total = 0;
    uint64_t preemptions = 0;
    uint64_t preempt_steps = 0;
    for (const auto& [id, t] : traces) {
        SCOPED_TRACE("trace " + std::to_string(id));
        FakeExecutor exec(t.vocab);
        const testing::DriverRun run =
            testing::run_engine(t.config, t.pool, t.requests, exec, /*check_invariants=*/true);
        ASSERT_TRUE(run.status.ok()) << run.status.to_string();
        total += t.steps.size();
        ASSERT_EQ(run.steps.size(), t.steps.size()) << "executed step count differs";

        std::map<RequestId, size_t> last_step;  // oracle: the step a request is last planned
        for (size_t i = 0; i < t.steps.size(); ++i) {
            const json& want = t.steps[i];
            const testing::DriverStep& got = run.steps[i];
            SCOPED_TRACE("step " + std::to_string(i) + " got " + got.plan.to_json());
            ASSERT_EQ(got.plan.step_id, want.at("step").get<uint64_t>());
            ASSERT_EQ(got.engine_step, want.at("engine_step").get<int64_t>());
            std::vector<ScheduledItem> items;
            for (const json& it : want.at("items")) {
                items.push_back({.id = it.at(0).get<RequestId>(),
                                 .num_computed = it.at(1).get<int64_t>(),
                                 .num_tokens = it.at(2).get<int64_t>()});
                last_step[items.back().id] = i;
            }
            ASSERT_EQ(got.plan.items, items);
            ASSERT_EQ(got.plan.preempted, want.at("preempted").get<std::vector<RequestId>>());
            // The JSON form is the oracle row minus kind/trace/engine_step.
            json row = want;
            row.erase("kind");
            row.erase("trace");
            row.erase("engine_step");
            ASSERT_EQ(json::parse(got.plan.to_json()), row);
            preempt_steps += got.plan.preempted.empty() ? 0U : 1U;
            ++matched;
        }
        // Finishes: each request finishes in the step it was last planned.
        for (size_t i = 0; i < run.steps.size(); ++i) {
            for (const RequestId f : run.steps[i].finished) {
                EXPECT_EQ(last_step.at(f), i) << "request " << f << " finish step";
            }
        }
        ASSERT_EQ(run.finished.size(), t.results.size());
        for (const Request& r : run.finished) {
            const json& want = t.results.at(r.id);
            EXPECT_EQ(r.output, want.at("output").get<std::vector<TokenId>>())
                << "request " << r.id;
            EXPECT_EQ(r.preemptions, want.at("preemptions").get<int32_t>()) << "request " << r.id;
            EXPECT_EQ(r.output, fake_reference(r.prompt, r.max_new_tokens, t.vocab));
        }
        preemptions += run.preemptions;
    }
    std::cout << "trace replay: " << matched << " / " << total << " steps matched; " << preemptions
              << " preemptions in " << preempt_steps << " steps\n";
    EXPECT_EQ(matched, total);
    EXPECT_GT(preemptions, 0U);  // the oracle covers recompute preemption
}

}  // namespace
}  // namespace ulie::scheduler
