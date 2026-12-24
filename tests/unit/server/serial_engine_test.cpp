// SPDX-License-Identifier: Apache-2.0
// serial_engine_test.cpp: the one-thread engine behind EngineChannel with the fake runner:
// ordered events, bounded queue, cancel (queued and running), errors, drain and shutdown.

#include "server/runners/serial_engine.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "server/runners/engine_channel.h"
#include "server/runners/fake_runner.h"

namespace {

using namespace ulie::server;
using namespace std::chrono_literals;

EngineRequest request(RequestId id, std::int64_t max_tokens) {
    return {.id = id,
            .public_id = "r" + std::to_string(id),
            .prompt = {1, 2},
            .max_tokens = max_tokens,
            .sampling = {}};
}

// Reads events until the last one; returns the ids and the final event.
std::pair<std::vector<TokenId>, EngineEvent> drain(RequestStream& stream) {
    std::vector<TokenId> ids;
    for (;;) {
        std::optional<EngineEvent> e = stream.next(5s);
        if (!e.has_value()) {
            ADD_FAILURE() << "no event within 5 s";
            return {ids, {}};
        }
        ids.insert(ids.end(), e->tokens.begin(), e->tokens.end());
        if (e->finish != FinishReason::kNone) {
            return {ids, std::move(*e)};
        }
    }
}

template <class Pred>
bool wait_until(Pred pred) {
    for (int i = 0; i < 500; ++i) {
        if (pred()) {
            return true;
        }
        std::this_thread::sleep_for(10ms);
    }
    return pred();
}

struct Fixture {
    explicit Fixture(FakeRunnerOptions options = {}, std::size_t max_waiting = 4) {
        auto runner = std::make_unique<FakeRunner>(std::move(options));
        fake = runner.get();
        engine = std::make_unique<SerialEngine>(std::move(runner), max_waiting, nullptr);
        engine->start();
    }

    FakeRunner* fake = nullptr;
    std::unique_ptr<SerialEngine> engine;
};

TEST(SerialEngine, GeneratesTheFakeReplyInOrder) {
    Fixture f({.reply = "abc", .token_delay = 0ms, .eos_after = -1, .fail_after = -1});
    auto stream = f.engine->submit(request(1, 5));
    ASSERT_TRUE(stream.ok());
    const auto [ids, last] = drain(**stream);
    EXPECT_EQ(ids, (std::vector<TokenId>{'a', 'b', 'c', 'a', 'b'}));
    EXPECT_EQ(last.finish, FinishReason::kLength);
    EXPECT_EQ(last.completion_tokens, 5);
}

TEST(SerialEngine, EosFinishesWithStop) {
    Fixture f({.reply = "abc", .token_delay = 0ms, .eos_after = 2, .fail_after = -1});
    auto stream = f.engine->submit(request(1, 10));
    ASSERT_TRUE(stream.ok());
    const auto [ids, last] = drain(**stream);
    EXPECT_EQ(ids.size(), 2U);
    EXPECT_EQ(last.finish, FinishReason::kStop);
}

TEST(SerialEngine, RunnerErrorFailsOnlyThatRequest) {
    Fixture f({.reply = "abc", .token_delay = 0ms, .eos_after = -1, .fail_after = 1});
    auto stream = f.engine->submit(request(1, 10));
    ASSERT_TRUE(stream.ok());
    const auto [ids, last] = drain(**stream);
    EXPECT_EQ(ids.size(), 1U);
    EXPECT_EQ(last.finish, FinishReason::kError);
    EXPECT_FALSE(last.error.ok());
    EXPECT_EQ(f.engine->state(), EngineState::kReady);
}

TEST(SerialEngine, RejectsWhatTheServerShouldHaveCaught) {
    Fixture f;
    EngineRequest empty = request(1, 4);
    empty.prompt.clear();
    EXPECT_EQ(f.engine->submit(empty).status().code(), ulie::ErrorCode::kInvalidArgument);
    EXPECT_EQ(f.engine->submit(request(2, 0)).status().code(), ulie::ErrorCode::kInvalidArgument);
}

TEST(SerialEngine, BoundedQueueRejectsWhenFull) {
    Fixture f({}, /*max_waiting=*/2);
    f.fake->pause();
    auto running = f.engine->submit(request(1, 2));
    ASSERT_TRUE(running.ok());
    ASSERT_TRUE(wait_until([&] { return f.fake->started() == 1; }));
    auto w1 = f.engine->submit(request(2, 2));
    auto w2 = f.engine->submit(request(3, 2));
    ASSERT_TRUE(w1.ok());
    ASSERT_TRUE(w2.ok());
    EXPECT_EQ(f.engine->stats().waiting, 2U);
    EXPECT_EQ(f.engine->stats().running, 1U);
    const auto full = f.engine->submit(request(4, 2));
    EXPECT_EQ(full.status().code(), ulie::ErrorCode::kResourceExhausted);
    f.fake->resume();
    EXPECT_EQ(drain(**running).second.finish, FinishReason::kLength);
    EXPECT_EQ(drain(**w1).second.finish, FinishReason::kLength);
    EXPECT_EQ(drain(**w2).second.finish, FinishReason::kLength);
}

TEST(SerialEngine, CancelQueuedAndRunning) {
    Fixture f({.reply = "x", .token_delay = 5ms, .eos_after = -1, .fail_after = -1});
    auto running = f.engine->submit(request(1, 100000));
    auto queued = f.engine->submit(request(2, 5));
    ASSERT_TRUE(running.ok());
    ASSERT_TRUE(queued.ok());
    f.engine->cancel(2);
    EXPECT_EQ(drain(**queued).second.finish, FinishReason::kAbort);
    ASSERT_TRUE((*running)->next(5s).has_value());  // it is generating
    f.engine->cancel(1);
    EXPECT_EQ(drain(**running).second.finish, FinishReason::kAbort);
    EXPECT_EQ(f.fake->aborted(), 1);
    f.engine->cancel(99);  // unknown: ignored
    EXPECT_TRUE(wait_until([&] { return f.engine->stats().running == 0; }));
}

TEST(SerialEngine, DrainFinishesAdmittedWorkAndRefusesNew) {
    Fixture f({.reply = "x", .token_delay = 1ms, .eos_after = -1, .fail_after = -1});
    auto a = f.engine->submit(request(1, 20));
    ASSERT_TRUE(a.ok());
    f.engine->begin_drain();
    EXPECT_EQ(f.engine->state(), EngineState::kDraining);
    EXPECT_EQ(f.engine->submit(request(2, 1)).status().code(), ulie::ErrorCode::kCancelled);
    EXPECT_TRUE(f.engine->shutdown(5s));
    EXPECT_EQ(drain(**a).second.finish, FinishReason::kLength);
    EXPECT_EQ(f.engine->state(), EngineState::kStopped);
    EXPECT_TRUE(f.engine->shutdown(0ms));  // twice is fine
}

TEST(SerialEngine, ShutdownTimeoutCancelsTheRest) {
    Fixture f({.reply = "x", .token_delay = 5ms, .eos_after = -1, .fail_after = -1});
    auto a = f.engine->submit(request(1, 100000));
    auto b = f.engine->submit(request(2, 100000));
    ASSERT_TRUE(a.ok());
    ASSERT_TRUE(b.ok());
    EXPECT_FALSE(f.engine->shutdown(20ms));
    EXPECT_EQ(drain(**a).second.finish, FinishReason::kAbort);
    EXPECT_EQ(drain(**b).second.finish, FinishReason::kAbort);
}

TEST(SerialEngine, ChoicesRunOneAfterTheOther) {
    // ST3: every choice ends once; cancelling one choice leaves the next one alone.
    Fixture f({.reply = "xy", .token_delay = 1ms, .eos_after = -1, .fail_after = -1});
    EngineRequest r = request(1, 50);
    r.n = 3;
    auto stream = f.engine->submit(std::move(r));
    ASSERT_TRUE(stream.ok());
    std::vector<std::int64_t> tokens(3);
    std::vector<FinishReason> finish(3, FinishReason::kNone);
    for (int ended = 0; ended < 3;) {
        const auto event = (*stream)->next(5s);
        ASSERT_TRUE(event.has_value());
        const auto c = static_cast<std::size_t>(event->choice);
        ASSERT_LT(c, 3U);
        tokens[c] += static_cast<std::int64_t>(event->tokens.size());
        if (c == 1 && tokens[c] == 3) {
            f.engine->cancel_choice(1, 1);
        }
        if (event->finish != FinishReason::kNone) {
            EXPECT_EQ(finish[c], FinishReason::kNone);
            finish[c] = event->finish;
            ++ended;
        }
    }
    EXPECT_EQ(finish, (std::vector<FinishReason>{FinishReason::kLength, FinishReason::kAbort,
                                                 FinishReason::kLength}));
    EXPECT_EQ(tokens[0], 50);
    EXPECT_LT(tokens[1], 50);
    EXPECT_EQ(tokens[2], 50);
}

}  // namespace
