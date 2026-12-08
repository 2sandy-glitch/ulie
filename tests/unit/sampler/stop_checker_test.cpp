// SPDX-License-Identifier: Apache-2.0
// stop_checker_test.cpp: EOS ids (two of them), ignore_eos, stop token ids, max_tokens, and stop
// strings: across 2 and 3 tokens, overlapping, at the very start, hold-back never sending part of
// a stop string, streamed text equal to one-piece text, Tamil and emoji stops.

#include "sampler/stop_checker.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "sampler/sampling_params.h"
#include "sampler_test_util.h"

namespace {

using ulie::sampler::finish_reason_name;
using ulie::sampler::FinishReason;
using ulie::sampler::SamplingParams;
using ulie::sampler::StopChecker;
using ulie::sampler::testing::valid_utf8;

constexpr std::array<int32_t, 2> kEos = {151645, 151643};  // two EOS ids, as Qwen3 has

SamplingParams with_stops(std::vector<std::string> stops, int64_t max_tokens = 100) {
    SamplingParams p;
    p.stop = std::move(stops);
    p.max_tokens = max_tokens;
    return p;
}

struct Streamed {
    std::vector<std::string> sent;  // each non-empty chunk sent while streaming
    std::string text;               // everything sent, finish() included
    FinishReason reason = FinishReason::kNone;
    std::size_t tokens = 0;
};

// Feeds text pieces as tokens with ids 1, 2, ... (no stop ids) through a checker.
Streamed stream(const SamplingParams& p, const std::vector<std::string>& pieces) {
    StopChecker checker(p, kEos);
    Streamed run;
    int32_t id = 1;
    for (const std::string& piece : pieces) {
        if (checker.accept_token(id++)) {
            const std::string out = checker.add_text(piece);
            if (!out.empty()) {
                run.sent.push_back(out);
            }
            run.text += out;
        }
        if (checker.finished()) {
            break;
        }
    }
    run.text += checker.finish();
    run.reason = checker.reason();
    run.tokens = checker.tokens();
    return run;
}

TEST(StopChecker, FinishReasonNames) {
    EXPECT_EQ(finish_reason_name(FinishReason::kStop), "stop");
    EXPECT_EQ(finish_reason_name(FinishReason::kLength), "length");
    EXPECT_EQ(finish_reason_name(FinishReason::kNone), "");
}

TEST(StopChecker, EitherEosIdStopsAndIsNotText) {
    for (const int32_t eos : kEos) {
        StopChecker c(SamplingParams{}, kEos);
        ASSERT_TRUE(c.accept_token(10));
        EXPECT_EQ(c.add_text("Hi"), "Hi");
        EXPECT_FALSE(c.finished());
        EXPECT_FALSE(c.accept_token(eos));
        EXPECT_TRUE(c.finished());
        EXPECT_EQ(c.reason(), FinishReason::kStop);
        EXPECT_EQ(c.tokens(), 2U);
        EXPECT_EQ(c.finish(), "");
    }
}

TEST(StopChecker, IgnoreEosKeepsGoing) {
    SamplingParams p;
    p.ignore_eos = true;
    p.max_tokens = 3;
    StopChecker c(p, kEos);
    EXPECT_TRUE(c.accept_token(kEos[0]));
    EXPECT_TRUE(c.accept_token(kEos[1]));
    EXPECT_FALSE(c.finished());
    EXPECT_TRUE(c.accept_token(kEos[0]));
    EXPECT_EQ(c.reason(), FinishReason::kLength);
}

TEST(StopChecker, StopTokenIdsStopEvenWithIgnoreEos) {
    SamplingParams p;
    p.ignore_eos = true;
    p.stop_token_ids = {77};
    StopChecker c(p, kEos);
    EXPECT_TRUE(c.accept_token(5));
    EXPECT_FALSE(c.accept_token(77));
    EXPECT_EQ(c.reason(), FinishReason::kStop);
}

TEST(StopChecker, MaxTokensEndsWithLengthAndKeepsTheLastText) {
    const Streamed r = stream(with_stops({}, 3), {"a", "b", "c", "d"});
    EXPECT_EQ(r.text, "abc");
    EXPECT_EQ(r.reason, FinishReason::kLength);
    EXPECT_EQ(r.tokens, 3U);
}

TEST(StopChecker, StopIdReleasesHeldText) {
    SamplingParams p = with_stops({"STOP"});
    p.stop_token_ids = {99};
    StopChecker c(p, kEos);
    ASSERT_TRUE(c.accept_token(1));
    EXPECT_EQ(c.add_text("ab"), "");  // the last 3 bytes (len("STOP") - 1) are always held
    ASSERT_FALSE(c.accept_token(99));
    EXPECT_EQ(c.finish(), "ab");
}

TEST(StopChecker, StopStringInOneToken) {
    const Streamed r = stream(with_stops({"\n\n"}), {"Hello", " world", "\n\nNext"});
    EXPECT_EQ(r.text, "Hello world");
    EXPECT_EQ(r.reason, FinishReason::kStop);
}

TEST(StopChecker, StopStringSpanningTwoTokens) {
    const Streamed r = stream(with_stops({"END"}), {"one two E", "ND three"});
    EXPECT_EQ(r.text, "one two ");
    EXPECT_EQ(r.reason, FinishReason::kStop);
    EXPECT_EQ(r.tokens, 2U);
}

TEST(StopChecker, StopStringSpanningThreeTokens) {
    const Streamed r = stream(with_stops({"<|end|>"}), {"done <|", "en", "d|> tail"});
    EXPECT_EQ(r.text, "done ");
    EXPECT_EQ(r.reason, FinishReason::kStop);
    EXPECT_EQ(r.tokens, 3U);
}

TEST(StopChecker, StopAtTheVeryStart) {
    const Streamed r = stream(with_stops({"###"}), {"###", "more"});
    EXPECT_EQ(r.text, "");
    EXPECT_TRUE(r.sent.empty());
    EXPECT_EQ(r.reason, FinishReason::kStop);
}

TEST(StopChecker, OverlappingStopsTheEarliestEndWins) {
    // "bc" ends before "abcd" does, in one piece or split.
    EXPECT_EQ(stream(with_stops({"abcd", "bc"}), {"xabcd"}).text, "xa");
    EXPECT_EQ(stream(with_stops({"abcd", "bc"}), {"xab", "cd"}).text, "xa");
    // Same end: the one that starts first.
    EXPECT_EQ(stream(with_stops({"bc", "abc"}), {"xabc"}).text, "x");
    // A stop that is a prefix of another: the shorter ends first.
    EXPECT_EQ(stream(with_stops({"ab", "abab"}), {"zab", "ab"}).text, "z");
}

TEST(StopChecker, MatchedStopIsReported) {
    StopChecker c(with_stops({"foo", "bar"}), kEos);
    ASSERT_TRUE(c.accept_token(1));
    EXPECT_EQ(c.add_text("xbarfoo"), "x");
    EXPECT_EQ(c.matched_stop(), "bar");
}

TEST(StopChecker, HoldBackNeverSendsPartOfAStop) {
    // The text comes close to the stop string twice before it really appears.
    const std::vector<std::string> pieces = {"wor", "ld", " worl", "d!", " end"};
    const Streamed r = stream(with_stops({"world!"}), pieces);
    EXPECT_EQ(r.text, "world ");
    // Every streamed prefix is a prefix of the final text, so nothing sent was ever taken back,
    // and no chunk ends in a partial stop string that later completed.
    std::string sofar;
    for (const std::string& chunk : r.sent) {
        sofar += chunk;
        EXPECT_EQ(r.text.compare(0, sofar.size(), sofar), 0) << sofar;
    }
}

TEST(StopChecker, NoStopReleasesEverythingAtFinish) {
    const Streamed r = stream(with_stops({"zzz"}, 3), {"ab", "cz", "z"});
    EXPECT_EQ(r.text, "abczz");
    EXPECT_EQ(r.reason, FinishReason::kLength);
}

TEST(StopChecker, WithoutStopStringsNothingIsHeld) {
    StopChecker c(SamplingParams{}, kEos);
    ASSERT_TRUE(c.accept_token(1));
    EXPECT_EQ(c.add_text("abc"), "abc");
}

// Earliest-ending stop match on the whole text: the reference for the property test.
std::string reference_output(const std::string& text, const std::vector<std::string>& stops) {
    for (std::size_t end = 1; end <= text.size(); ++end) {
        std::size_t best = std::string::npos;
        for (const std::string& s : stops) {
            if (s.size() <= end && text.compare(end - s.size(), s.size(), s) == 0) {
                best = std::min(best, end - s.size());
            }
        }
        if (best != std::string::npos) {
            return text.substr(0, best);
        }
    }
    return text;
}

TEST(StopChecker, StreamedEqualsOnePieceForAnySplit) {
    std::mt19937 rng(2026);
    const std::vector<std::string> stops = {"abc", "cab", "bb", "aaaa"};
    for (int trial = 0; trial < 2000; ++trial) {
        std::string text;
        const std::size_t len = 1 + (rng() % 30);
        for (std::size_t i = 0; i < len; ++i) {
            text.push_back(static_cast<char>('a' + (rng() % 3)));
        }
        std::vector<std::string> pieces;
        for (std::size_t i = 0; i < text.size();) {
            const std::size_t n = 1 + (rng() % 4);
            pieces.push_back(text.substr(i, n));
            i += n;
        }
        const std::string expected = reference_output(text, stops);
        EXPECT_EQ(stream(with_stops(stops), {text}).text, expected) << text;
        EXPECT_EQ(stream(with_stops(stops), pieces).text, expected) << text;
    }
}

TEST(StopChecker, TamilStopStringAcrossTokens) {
    // "வணக்கம் நண்பா" streamed one character per token; stop at "நண்" (2 characters, 6 bytes).
    const std::vector<std::string> pieces = {"வ", "ண", "க", "்", "க", "ம", "்",
                                             " ", "ந", "ண", "்", "ப", "ா"};
    const Streamed r = stream(with_stops({"நண்"}), pieces);
    EXPECT_EQ(r.text, "வணக்கம் ");
    EXPECT_EQ(r.reason, FinishReason::kStop);
    for (const std::string& chunk : r.sent) {
        EXPECT_TRUE(valid_utf8(chunk)) << "split character in a sent chunk";
    }
}

TEST(StopChecker, HoldBackNeverSplitsACharacter) {
    // The stop string is 7 bytes, so 6 bytes are held: that cut falls inside "த" (3 bytes) and
    // must move back to the character start.
    const Streamed r = stream(with_stops({"STOP!!!"}), {"aத", "bத", "cத", "d"});
    EXPECT_EQ(r.text, "aதbதcதd");
    for (const std::string& chunk : r.sent) {
        EXPECT_TRUE(valid_utf8(chunk)) << chunk;
    }
}

TEST(StopChecker, EmojiStopString) {
    // 👍🏽 is two code points (8 bytes); the tokens split it between them.
    const Streamed r = stream(with_stops({"👍🏽"}), {"ok ", "👍", "🏽", " more"});
    EXPECT_EQ(r.text, "ok ");
    EXPECT_EQ(r.reason, FinishReason::kStop);
    // A thumbs-up with another skin tone is not the stop string.
    const Streamed other = stream(with_stops({"👍🏽"}), {"ok ", "👍", "🏿", " more"});
    EXPECT_EQ(other.text, "ok 👍🏿 more");
    for (const std::string& chunk : other.sent) {
        EXPECT_TRUE(valid_utf8(chunk)) << chunk;
    }
}

}  // namespace
