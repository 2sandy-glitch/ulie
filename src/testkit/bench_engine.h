// SPDX-License-Identifier: Apache-2.0
// testkit/bench_engine.h: runs `ulie bench` requests through the engine on the calling thread and
// records when each token arrives (T29).
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "engine/engine.h"
#include "ulie/status.h"

namespace ulie::testkit {

using BenchClock = std::chrono::steady_clock;

// `length` prompt ids drawn from `seed`, away from the special ids at both ends of the vocabulary.
std::vector<int32_t> prompt_ids(uint32_t seed, int length, int64_t vocab);

struct Timeline {
    BenchClock::time_point submitted{};
    std::vector<BenchClock::time_point> tokens;  // arrival time of each new token
    bool finished = false;
    bool ok = false;  // finished by length, without an error
    std::string error;
};

// Makes an engine that reports to `sink` (CPU model or GPU runner).
using EngineMaker = std::function<Result<std::unique_ptr<engine::Engine>>(engine::OutputSink)>;

// Submits every prompt at once, steps the engine on this thread until all finish, and returns
// each request's token arrival times. Greedy, EOS ignored, exactly `max_tokens` new tokens.
Result<std::vector<Timeline>> run_engine(const EngineMaker& make,
                                         const std::vector<std::vector<int32_t>>& prompts,
                                         int max_tokens);

// True when every request finished by length with `max_tokens` tokens; else `why` says which not.
bool all_ok(const std::vector<Timeline>& lines, int max_tokens, std::string* why);

}  // namespace ulie::testkit
