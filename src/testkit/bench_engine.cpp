// SPDX-License-Identifier: Apache-2.0
// testkit/bench_engine.cpp: engine runs with token timestamps for `ulie bench`.

#include "testkit/bench_engine.h"

#include <algorithm>
#include <cstddef>
#include <random>
#include <utility>

namespace ulie::testkit {

// Prompt ids drawn from a fixed seed, away from the special ids at both ends of the vocabulary.
std::vector<int32_t> prompt_ids(uint32_t seed, int length, int64_t vocab) {
    std::mt19937 rng(seed);
    const int64_t lo = std::min<int64_t>(1000, vocab / 4);
    const int64_t hi = std::max<int64_t>(lo, std::min<int64_t>(vocab - 1000, vocab - 1));
    std::uniform_int_distribution<int64_t> pick(lo, hi);
    std::vector<int32_t> ids(static_cast<std::size_t>(length));
    for (int32_t& id : ids) {
        id = static_cast<int32_t>(pick(rng));
    }
    return ids;
}

// Submits every prompt at once, steps the engine on this thread until all finish, and returns
// each request's token arrival times. Greedy, EOS ignored, exactly `max_tokens` new tokens.
Result<std::vector<Timeline>> run_engine(const EngineMaker& make,
                                         const std::vector<std::vector<int32_t>>& prompts,
                                         int max_tokens) {
    std::vector<Timeline> lines(prompts.size());
    std::size_t finished = 0;
    auto sink = [&](engine::EngineOutput o) {
        const auto now = BenchClock::now();
        Timeline& t = lines[static_cast<std::size_t>(o.id) - 1];
        for (std::size_t i = 0; i < o.tokens.size(); ++i) {
            t.tokens.push_back(now);
        }
        if (o.finish != engine::FinishReason::kNone) {
            t.finished = true;
            t.ok = o.finish == engine::FinishReason::kLength;
            t.error = o.error.ok() ? std::string(engine::finish_reason_name(o.finish))
                                   : o.error.to_string();
            ++finished;
        }
    };
    ULIE_ASSIGN_OR_RETURN(std::unique_ptr<engine::Engine> e, make(sink));
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        engine::EngineRequest r;
        r.id = static_cast<engine::RequestId>(i + 1);
        r.prompt = prompts[i];
        r.params.temperature = 0.0F;
        r.params.max_tokens = max_tokens;
        r.params.ignore_eos = true;
        r.params.seed = 1;
        lines[i].submitted = BenchClock::now();
        ULIE_RETURN_IF_ERROR(e->submit(std::move(r)));
    }
    while (finished < prompts.size()) {
        ULIE_ASSIGN_OR_RETURN(const bool ran, e->step());
        if (!ran && finished < prompts.size()) {
            return Status::internal("the engine stopped with requests unfinished");
        }
    }
    return lines;
}

bool all_ok(const std::vector<Timeline>& lines, int max_tokens, std::string* why) {
    for (const Timeline& t : lines) {
        if (!t.ok || static_cast<int>(t.tokens.size()) != max_tokens) {
            *why = "a request ended with " + t.error + " after " + std::to_string(t.tokens.size()) +
                   " tokens";
            return false;
        }
    }
    return true;
}

}  // namespace ulie::testkit
