// SPDX-License-Identifier: Apache-2.0
// engine_test.cpp: the T15 engine loop on a tiny random Qwen3-style checkpoint, with the
// row-invariant gemm_blocked so batched rows equal rows run alone.
// - every request in a continuous batch (waiting queue, chunked prefill, mixed greedy and seeded
//   sampling) gets exactly the tokens sample_generate gives it alone;
// - the same with recompute preemption under a small KV pool;
// - a sampled stop id finishes with "stop"; cancels at random steps always give back every
//   block and row; the threaded engine serves concurrent submitters (ThreadSanitizer target);
// - bad configs and requests are refused, a full queue is kResourceExhausted, draining refuses;
// - out of memory inside a step fails that step's requests with kResourceExhausted and the
//   engine goes on serving (T33).
// Invariants (scheduler, KV, rows, diff-built page table == KV manager) hold after every step.

#include "engine/engine.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_kernels.h"
#include "engine/generate/sample_generate.h"
#include "engine/model_runner.h"
#include "loader_test_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "sampler/sampling_params.h"
#include "sampler/stop_checker.h"
#include "sampler/token_logprobs.h"
#include "tiny_model_util.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace {

using ulie::ErrorCode;
using ulie::engine::Engine;
using ulie::engine::EngineConfig;
using ulie::engine::EngineOutput;
using ulie::engine::EngineRequest;
using ulie::engine::FinishReason;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::write_text;
using ulie::models::cpu::LlamaCpuModel;
using ulie::sampler::SamplingParams;
using ulie::scheduler::AdmissionMode;

// vocab 48, hidden 16, 2 layers, 4 heads of 8 over 2 KV heads, MLP 24, QK-norm (Qwen3), EOS 2.
constexpr const char* kConfig = R"({
  "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
  "vocab_size": 48, "hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
  "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2
})";

struct Collected {
    std::vector<int32_t> tokens;
    std::vector<ulie::sampler::TokenLogprobs> logprobs;  // ST4: one per token, or none
    FinishReason finish = FinishReason::kNone;
    int finals = 0;
    int64_t completion = 0;
    uint64_t seed = 0;
    ulie::engine::RequestTimes first;  // times on the first output with a token
    bool times_stable = true;          // later outputs repeat the same times
};

// Choice c of request `id` is kept under this key; choice 0 under the id itself.
uint64_t choice_key(uint64_t id, int32_t choice) {
    return id + (static_cast<uint64_t>(choice) * 1'000'000);
}

// Thread-safe sink target.
class Outputs {
public:
    void add(const EngineOutput& out) {
        const std::lock_guard<std::mutex> lock(mutex_);
        Collected& c = by_id_[choice_key(out.id, out.choice)];
        if (!out.tokens.empty()) {
            if (c.tokens.empty()) {
                c.first = out.times;
            } else if (out.times.queued != c.first.queued ||
                       out.times.scheduled != c.first.scheduled ||
                       out.times.first_token != c.first.first_token) {
                c.times_stable = false;
            }
        }
        c.tokens.insert(c.tokens.end(), out.tokens.begin(), out.tokens.end());
        c.logprobs.insert(c.logprobs.end(), out.logprobs.begin(), out.logprobs.end());
        c.completion = out.completion_tokens;
        c.seed = out.seed;
        if (out.finish != FinishReason::kNone) {
            c.finish = out.finish;
            ++c.finals;
            ++finished_;
        }
        cv_.notify_all();
    }

    bool wait_finished(std::size_t n, std::chrono::seconds timeout) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, timeout, [&] { return finished_ >= n; });
    }

    std::map<uint64_t, Collected> snapshot() {
        const std::lock_guard<std::mutex> lock(mutex_);
        return by_id_;
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    std::map<uint64_t, Collected> by_id_;
    std::size_t finished_ = 0;
};

class TinyEngine : public ::testing::Test {
protected:
    void SetUp() override {
        write_text(dir_ / "config.json", kConfig);
        auto config = ulie::models::parse_model_config(kConfig);
        ASSERT_TRUE(config.ok()) << config.status().to_string();
        ulie::models::cpu::testing::write_model(*config, dir_ / "model.safetensors", true);
        kernels_ = ulie::cpu::cpu_kernels();
        kernels_.gemm = ulie::cpu::gemm_blocked;  // row-invariant: batched rows == alone
        auto model = LlamaCpuModel::load(dir_.path(), nullptr, kernels_);
        ASSERT_TRUE(model.ok()) << model.status().to_string();
        model_ = std::make_unique<LlamaCpuModel>(std::move(model).value());
    }

    std::unique_ptr<Engine> make(const EngineConfig& config) {
        auto e = Engine::create(config, *model_, [this](EngineOutput o) { out_.add(o); }, nullptr);
        EXPECT_TRUE(e.ok()) << e.status().to_string();
        return e.ok() ? std::move(e).value() : nullptr;
    }

    // Steps until idle, checking the invariants after every step.
    static void run_to_idle(Engine& e) {
        for (int i = 0; i < 10000; ++i) {
            auto ran = e.step();
            ASSERT_TRUE(ran.ok()) << ran.status().to_string();
            const ulie::Status inv = e.check_invariants();
            ASSERT_TRUE(inv.ok()) << inv.to_string();
            if (!*ran) {
                return;
            }
        }
        FAIL() << "engine did not become idle";
    }

    // The tokens sample_generate gives the request alone (same kernels, paged cache).
    std::vector<int32_t> alone(const std::vector<int32_t>& prompt, const SamplingParams& p) {
        ulie::sampler::StopChecker stop(p, {});
        auto r = ulie::engine::sample_generate(*model_, prompt, p, *p.seed, stop);
        EXPECT_TRUE(r.ok()) << r.status().to_string();
        return r.ok() ? r->tokens : std::vector<int32_t>{};
    }

    // A deterministic request mix: prompts of 3..20 tokens (never EOS), greedy and seeded
    // sampling, 5..12 new tokens, EOS ignored so the length is known.
    static std::vector<EngineRequest> requests(std::size_t n, uint32_t seed) {
        std::mt19937 rng(seed);
        std::vector<EngineRequest> out;
        for (std::size_t i = 0; i < n; ++i) {
            EngineRequest r;
            r.id = 100 + i;
            const std::size_t len = 3 + (rng() % 18);
            for (std::size_t t = 0; t < len; ++t) {
                r.prompt.push_back(3 + static_cast<int32_t>(rng() % 45));
            }
            r.params.temperature = (i % 2 == 0) ? 0.0F : 1.3F;
            r.params.top_k = (i % 3 == 0) ? 10 : 0;
            r.params.seed = 7 + i;
            r.params.max_tokens = 5 + static_cast<int64_t>(rng() % 8);
            r.params.ignore_eos = true;
            out.push_back(r);
        }
        return out;
    }

    void expect_equal_alone(const std::vector<EngineRequest>& reqs) {
        const auto got = out_.snapshot();
        for (const EngineRequest& r : reqs) {
            const auto it = got.find(r.id);
            ASSERT_NE(it, got.end()) << "no output for " << r.id;
            EXPECT_EQ(it->second.finals, 1) << r.id;
            EXPECT_EQ(it->second.finish, FinishReason::kLength) << r.id;
            EXPECT_EQ(it->second.tokens, alone(r.prompt, r.params)) << "request " << r.id;
            EXPECT_EQ(it->second.completion, r.params.max_tokens) << r.id;
        }
    }

    static EngineConfig small_config() {
        EngineConfig c;
        c.scheduler.max_num_batched_tokens = 8;  // long prompts are chunked
        c.scheduler.max_num_seqs = 4;            // the rest wait
        c.num_blocks = 64;
        c.block_size = 4;
        c.max_waiting = 32;
        return c;
    }

    TempDir dir_;
    ulie::cpu::CpuKernels kernels_;
    std::unique_ptr<LlamaCpuModel> model_;
    Outputs out_;
};

TEST_F(TinyEngine, BatchedEqualsAloneBitwise) {
    auto e = make(small_config());
    ASSERT_NE(e, nullptr);
    const auto reqs = requests(8, 1);
    for (const auto& r : reqs) {
        ASSERT_TRUE(e->submit(r).ok());
    }
    run_to_idle(*e);
    expect_equal_alone(reqs);
    EXPECT_EQ(e->stats().kv_blocks_used, 0);
    EXPECT_EQ(e->stats().running, 0U);
}

TEST_F(TinyEngine, ChunkedPrefillOnEqualsOffBitwise) {
    // T30: the same requests with chunking off (whole prompts), on with a small budget, and on
    // with a 3-token chunk cap give the same tokens, bit for bit. Prompts are 3..20 tokens.
    const auto base = requests(8, 11);
    EngineConfig off = small_config();
    off.scheduler.max_num_batched_tokens = 64;  // holds every request whole
    off.scheduler.enable_chunked_prefill = false;
    EngineConfig small_budget = small_config();  // budget 8: prompts over 8 are chunked
    EngineConfig capped = off;
    capped.scheduler.enable_chunked_prefill = true;
    capped.scheduler.long_prefill_token_threshold = 3;
    std::vector<uint64_t> steps;
    const std::vector<EngineConfig> configs = {off, small_budget, capped};
    for (std::size_t c = 0; c < configs.size(); ++c) {
        auto e = make(configs[c]);
        ASSERT_NE(e, nullptr);
        for (EngineRequest r : base) {
            r.id += 1000 * c;
            ASSERT_TRUE(e->submit(r).ok());
        }
        run_to_idle(*e);
        steps.push_back(e->stats().steps);
    }
    const auto got = out_.snapshot();
    for (const EngineRequest& r : base) {
        const Collected& whole = got.at(r.id);
        EXPECT_EQ(static_cast<int64_t>(whole.tokens.size()), r.params.max_tokens);
        EXPECT_EQ(got.at(r.id + 1000).tokens, whole.tokens) << "small budget, request " << r.id;
        EXPECT_EQ(got.at(r.id + 2000).tokens, whole.tokens) << "chunk cap 3, request " << r.id;
    }
    // Chunking really happened: the chunked runs needed more steps.
    EXPECT_GT(steps[1], steps[0]);
    EXPECT_GT(steps[2], steps[0]);
}

TEST_F(TinyEngine, PrefixCacheOnEqualsOffBitwise) {
    // T31: requests sharing a 13-token "system prompt" (some also a longer one) give the same
    // tokens with the prefix cache on as off and as each alone, bit for bit: in a roomy pool, and
    // in a tight pool where cached blocks are evicted and requests are preempted. Half the
    // requests arrive after the first half ended, so they hit blocks freed into the cache.
    auto base = requests(8, 21);
    std::vector<int32_t> system;
    for (int32_t t = 0; t < 13; ++t) {
        system.push_back(5 + (t * 7) % 40);
    }
    for (std::size_t i = 0; i < base.size(); ++i) {
        std::vector<int32_t> p = system;
        if (i % 3 == 0) {
            p.insert(p.end(), {9, 8, 7, 6, 5});  // a longer shared prefix for every third
        }
        p.insert(p.end(), base[i].prompt.begin(), base[i].prompt.end());
        base[i].prompt = std::move(p);
    }
    EngineConfig off = small_config();
    EngineConfig on = off;
    on.scheduler.enable_prefix_caching = true;
    EngineConfig tight = on;
    tight.scheduler.admission = AdmissionMode::kRecompute;
    tight.num_blocks = 14;  // 56 tokens: evictions and preemptions
    const std::vector<EngineConfig> configs = {off, on, tight};
    std::vector<ulie::engine::EngineStats> stats;
    for (std::size_t c = 0; c < configs.size(); ++c) {
        auto e = make(configs[c]);
        ASSERT_NE(e, nullptr);
        for (std::size_t half = 0; half < 2; ++half) {
            for (std::size_t i = half; i < base.size(); i += 2) {
                EngineRequest r = base[i];
                r.id += 1000 * c;
                ASSERT_TRUE(e->submit(r).ok());
            }
            run_to_idle(*e);
        }
        stats.push_back(e->stats());
    }
    expect_equal_alone(base);  // cache off equals alone
    const auto got = out_.snapshot();
    for (const EngineRequest& r : base) {
        const std::vector<int32_t>& want = got.at(r.id).tokens;
        EXPECT_EQ(got.at(r.id + 1000).tokens, want) << "cache on, request " << r.id;
        EXPECT_EQ(got.at(r.id + 2000).tokens, want) << "cache on, tight pool, request " << r.id;
    }
    EXPECT_EQ(stats[0].prefix_hit_tokens, 0U);
    EXPECT_GT(stats[1].prefix_hit_tokens, 0U);  // the cache was really used
    EXPECT_GT(stats[2].prefix_hit_tokens, 0U);
    EXPECT_GE(stats[1].prefix_query_tokens, stats[1].prefix_hit_tokens);
    EXPECT_EQ(stats[1].kv_blocks_used, 0);  // cached blocks are evictable, not used
}

// Sliding window (T37): the same tiny model with a window of 4 on both layers. Running requests
// give back the blocks their next token cannot see, so they hold at most 3 blocks of 4 (keys
// p-3..p span two blocks, plus the block being filled), yet every request still gets exactly the
// tokens it gets alone, with chunked prefill, prefix caching and preemption.
class TinyWindowedEngine : public TinyEngine {
protected:
    void SetUp() override {
        std::string config(kConfig);
        config.insert(
            config.rfind('}'),
            R"(, "use_sliding_window": true, "sliding_window": 4, "max_window_layers": 0)");
        write_text(dir_ / "config.json", config);
        auto parsed = ulie::models::parse_model_config(config);
        ASSERT_TRUE(parsed.ok()) << parsed.status().to_string();
        ulie::models::cpu::testing::write_model(*parsed, dir_ / "model.safetensors", true);
        kernels_ = ulie::cpu::cpu_kernels();
        kernels_.gemm = ulie::cpu::gemm_blocked;
        auto model = LlamaCpuModel::load(dir_.path(), nullptr, kernels_);
        ASSERT_TRUE(model.ok()) << model.status().to_string();
        model_ = std::make_unique<LlamaCpuModel>(std::move(model).value());
        ASSERT_EQ(model_->kv_free_window(), 4U);
    }

    // Steps until idle like run_to_idle, returning the most KV blocks in use after a step.
    static int64_t run_tracking_blocks(Engine& e) {
        int64_t peak = 0;
        for (int i = 0; i < 10000; ++i) {
            auto ran = e.step();
            EXPECT_TRUE(ran.ok()) << ran.status().to_string();
            const ulie::Status inv = e.check_invariants();
            EXPECT_TRUE(inv.ok()) << inv.to_string();
            peak = std::max(peak, static_cast<int64_t>(e.stats().kv_blocks_used));
            if (!ran.ok() || !*ran) {
                break;
            }
        }
        return peak;
    }
};

TEST_F(TinyWindowedEngine, FreesOldBlocksAndStillEqualsAlone) {
    EngineConfig roomy = small_config();
    EngineConfig cached = roomy;
    cached.scheduler.enable_prefix_caching = true;
    EngineConfig tight = roomy;
    tight.scheduler.admission = AdmissionMode::kRecompute;
    tight.num_blocks = 10;
    const auto reqs = requests(8, 5);
    const std::vector<EngineConfig> configs = {roomy, cached, tight};
    for (std::size_t c = 0; c < configs.size(); ++c) {
        auto e = make(configs[c]);
        ASSERT_NE(e, nullptr);
        for (EngineRequest r : reqs) {
            r.id += 1000 * c;
            ASSERT_TRUE(e->submit(r).ok());
        }
        const int64_t peak = run_tracking_blocks(*e);
        // After a step, each of at most 4 running requests holds at most 3 blocks; a prefill
        // chunk of up to 8 tokens may hold 2 more before its step ends.
        EXPECT_LE(peak, 4 * 3 + 2) << "config " << c;
        EXPECT_EQ(e->stats().kv_blocks_used, 0);
    }
    const auto got = out_.snapshot();
    expect_equal_alone(reqs);
    for (const EngineRequest& r : reqs) {
        EXPECT_EQ(got.at(r.id + 1000).tokens, got.at(r.id).tokens) << "prefix cache, " << r.id;
        EXPECT_EQ(got.at(r.id + 2000).tokens, got.at(r.id).tokens) << "tight pool, " << r.id;
    }
}

TEST_F(TinyEngine, LogprobsComeFromTheRawLogitsAndChangeNoToken) {
    // ST4: half the requests ask for log-probabilities. Every request keeps the tokens it gets
    // alone, and each value equals the log-softmax of the raw logits of the sequence run alone:
    // temperature, top-k and logit bias change which token is picked, never its log-probability.
    auto reqs = requests(8, 31);
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        reqs[i].params.logit_bias = {{5, 1.5F}};
        if (i % 4 < 2) {
            reqs[i].params.logprobs = static_cast<int32_t>(i);
        }
    }
    auto e = make(small_config());
    ASSERT_NE(e, nullptr);
    for (const auto& r : reqs) {
        ASSERT_TRUE(e->submit(r).ok());
    }
    run_to_idle(*e);
    expect_equal_alone(reqs);
    const auto got = out_.snapshot();
    for (const EngineRequest& r : reqs) {
        SCOPED_TRACE(r.id);
        const Collected& c = got.at(r.id);
        if (!r.params.logprobs.has_value()) {
            EXPECT_TRUE(c.logprobs.empty());
            continue;
        }
        ASSERT_EQ(c.logprobs.size(), c.tokens.size());
        ulie::sampler::StopChecker stop(r.params, {});
        auto alone = ulie::engine::sample_generate(
            *model_, r.prompt, r.params, *r.params.seed, stop,
            [&](const ulie::engine::SampleStep& s) {
                const auto want =
                    ulie::sampler::token_logprobs(s.logits, s.token, *r.params.logprobs);
                EXPECT_EQ(c.logprobs[s.step].logprob, want.logprob) << s.step;
                EXPECT_EQ(c.logprobs[s.step].top, want.top) << s.step;
                return ulie::Status{};
            });
        ASSERT_TRUE(alone.ok());
    }
}

TEST_F(TinyEngine, ReportsThePromptTokensServedFromThePrefixCache) {
    // #157: the same 14-token prompt twice. The second time its three full blocks of 4 come from
    // the cache, and every output says so; with the cache off nothing does.
    for (const bool cache : {true, false}) {
        EngineConfig c = small_config();
        c.scheduler.enable_prefix_caching = cache;
        std::map<uint64_t, std::vector<int64_t>> cached;  // by request, every output's value
        auto e = Engine::create(
            c, *model_,
            [&cached](const EngineOutput& o) { cached[o.id].push_back(o.cached_tokens); }, nullptr);
        ASSERT_TRUE(e.ok());
        EngineRequest r = requests(1, 3)[0];
        r.prompt = {9, 8, 7, 6, 5, 4, 3, 9, 8, 7, 6, 5, 4, 3};
        r.params.max_tokens = 3;
        for (const uint64_t id : {1U, 2U}) {
            r.id = id;
            ASSERT_TRUE((*e)->submit(r).ok());
            run_to_idle(**e);
        }
        EXPECT_EQ(cached[1], std::vector<int64_t>(3, 0));
        EXPECT_EQ(cached[2], std::vector<int64_t>(3, cache ? 12 : 0));
    }
}

TEST_F(TinyEngine, BlocksFoundAgainAfterAPreemptionAreNotCachedPromptTokens) {
    EngineConfig c = small_config();
    c.scheduler.enable_prefix_caching = true;
    c.scheduler.admission = AdmissionMode::kRecompute;
    c.scheduler.max_num_batched_tokens = 16;
    c.num_blocks = 12;  // too few for 4 running requests: some are preempted and come back
    auto reqs = requests(6, 2);
    std::map<uint64_t, int64_t> cached;
    auto e = Engine::create(
        c, *model_, [&cached](const EngineOutput& o) { cached[o.id] += o.cached_tokens; }, nullptr);
    ASSERT_TRUE(e.ok());
    for (EngineRequest& r : reqs) {
        r.params.max_tokens = 12;
        ASSERT_TRUE((*e)->submit(r).ok());
    }
    run_to_idle(**e);
    const auto stats = (*e)->stats();
    ASSERT_GT(stats.preemptions, 0U);
    ASSERT_GT(stats.prefix_hit_tokens, 0U);  // the preempted requests did find their blocks
    for (const auto& [id, tokens] : cached) {
        EXPECT_EQ(tokens, 0) << "request " << id;  // all prompts differ
    }
}

TEST_F(TinyEngine, ChoicesEqualSingleRunsWithTheirSeeds) {
    // ST3: choice c of a request with seed s gives exactly the tokens (and log-probabilities) of a
    // single request with seed s + c: in a roomy pool, with the prefix cache, and in a tight pool
    // where choices are preempted and recomputed one by one. The prompt is prefilled once.
    auto base = requests(6, 41);
    for (std::size_t i = 0; i < base.size(); ++i) {
        base[i].n = 1 + static_cast<int32_t>(i % 4);
        base[i].params.temperature = i == 2 ? 0.0F : 1.3F;
        base[i].params.logprobs = 3;
    }
    EngineConfig roomy = small_config();
    EngineConfig cached = roomy;
    cached.scheduler.enable_prefix_caching = true;
    EngineConfig tight = roomy;
    tight.scheduler.admission = AdmissionMode::kRecompute;
    tight.num_blocks = 12;  // 48 tokens
    uint64_t offset = 0;
    for (const EngineConfig& config : {roomy, cached, tight}) {
        auto e = make(config);
        ASSERT_NE(e, nullptr);
        for (EngineRequest r : base) {
            r.id += offset;
            ASSERT_TRUE(e->submit(r).ok());
        }
        run_to_idle(*e);
        EXPECT_EQ(e->stats().kv_blocks_used, 0);
        if (config.scheduler.admission == AdmissionMode::kRecompute) {
            EXPECT_GT(e->stats().preemptions, 0U);
        }
        offset += 1000;
    }
    const auto got = out_.snapshot();
    for (uint64_t run = 0; run < 3; ++run) {
        for (const EngineRequest& r : base) {
            for (int32_t c = 0; c < r.n; ++c) {
                SCOPED_TRACE("run " + std::to_string(run) + " request " + std::to_string(r.id) +
                             " choice " + std::to_string(c));
                const Collected& g = got.at(choice_key(r.id + (1000 * run), c));
                SamplingParams single = r.params;
                single.seed = *r.params.seed + static_cast<uint64_t>(c);
                EXPECT_EQ(g.tokens, alone(r.prompt, single));
                EXPECT_EQ(g.finals, 1);
                EXPECT_EQ(g.finish, FinishReason::kLength);
                EXPECT_EQ(g.seed, *single.seed);
                EXPECT_EQ(g.logprobs.size(), g.tokens.size());
                EXPECT_TRUE(g.times_stable);
            }
        }
    }
}

TEST_F(TinyEngine, ChoicesPrefillThePromptOnce) {
    EngineConfig c = small_config();
    c.scheduler.max_num_batched_tokens = 64;
    auto e = make(c);
    ASSERT_NE(e, nullptr);
    EngineRequest r = requests(1, 3)[0];
    r.prompt.assign(18, 7);  // four full blocks and a shared half-filled one
    r.params.max_tokens = 4;
    r.n = 4;
    ASSERT_TRUE(e->submit(r).ok());
    EXPECT_EQ(e->stats().waiting, 4U);
    ASSERT_TRUE(*e->step());
    EXPECT_EQ(e->stats().running, 4U);
    EXPECT_EQ(e->stats().kv_blocks_used, 5);  // the prompt's blocks, counted once
    ASSERT_TRUE(*e->step());
    EXPECT_EQ(e->stats().kv_blocks_used, 4 + 4);  // each choice has its own last block now
    run_to_idle(*e);
    EXPECT_EQ(e->stats().steps, 4U);  // one prefill, three decode steps
}

TEST_F(TinyEngine, AStopIdEndsOnlyItsChoiceAndCancelsWork) {
    auto e = make(small_config());
    ASSERT_NE(e, nullptr);
    EngineRequest r = requests(1, 3)[0];
    r.params.temperature = 1.3F;
    r.params.max_tokens = 12;
    r.n = 3;
    // Choice 1's third token becomes a stop id, if it is not in the others' first tokens.
    std::vector<std::vector<int32_t>> single;
    for (uint64_t c = 0; c < 3; ++c) {
        SamplingParams p = r.params;
        p.seed = *r.params.seed + c;
        single.push_back(alone(r.prompt, p));
    }
    const int32_t stop = single[1][2];
    r.params.stop_token_ids = {stop};
    ASSERT_TRUE(e->submit(r).ok());
    run_to_idle(*e);
    const auto got = out_.snapshot();
    for (int32_t c = 0; c < 3; ++c) {
        const auto& all = single[static_cast<std::size_t>(c)];
        const auto at = std::ranges::find(all, stop);
        const Collected& g = got.at(choice_key(r.id, c));
        EXPECT_EQ(g.finish, at == all.end() ? FinishReason::kLength : FinishReason::kStop) << c;
        const std::vector<int32_t> want(all.begin(), at == all.end() ? at : at + 1);
        EXPECT_EQ(g.tokens, want) << c;
    }

    // One choice cancelled, then the whole request, before and after the prompt is done.
    EngineRequest again = r;
    again.id += 1;
    again.params.stop_token_ids.clear();
    ASSERT_TRUE(e->submit(again).ok());
    while (out_.snapshot()[again.id].tokens.empty()) {
        ASSERT_TRUE(*e->step());
    }
    e->cancel_choice(again.id, 1);
    ASSERT_TRUE(*e->step());
    EXPECT_EQ(e->stats().running, 2U);
    EXPECT_TRUE(e->check_invariants().ok()) << e->check_invariants().to_string();
    e->cancel(again.id);
    EngineRequest queued = again;
    queued.id += 1;
    ASSERT_TRUE(e->submit(queued).ok());
    e->cancel(queued.id);
    run_to_idle(*e);
    const auto after = out_.snapshot();
    for (const uint64_t id : {again.id, queued.id}) {
        for (int32_t c = 0; c < 3; ++c) {
            EXPECT_EQ(after.at(choice_key(id, c)).finish, FinishReason::kAbort) << id << " " << c;
            EXPECT_EQ(after.at(choice_key(id, c)).finals, 1) << id << " " << c;
        }
    }
    EXPECT_EQ(e->stats().kv_blocks_used, 0);
}

TEST_F(TinyEngine, BadChoiceCountsAreRefused) {
    auto e = make(small_config());  // 4 running sequences at most
    ASSERT_NE(e, nullptr);
    EngineRequest r = requests(1, 3)[0];
    r.n = 0;
    EXPECT_EQ(e->submit(r).code(), ErrorCode::kInvalidArgument);
    r.n = 5;
    EXPECT_EQ(e->submit(r).code(), ErrorCode::kInvalidArgument);
}

// Calls a hook in every step, between taking the inbox and publishing the counters.
class HookedRunner final : public ulie::engine::ModelRunner {
public:
    HookedRunner(std::unique_ptr<ulie::engine::ModelRunner> inner, std::function<void()> hook)
        : inner_(std::move(inner)), hook_(std::move(hook)) {}

    ulie::Status apply_diffs(std::span<const ulie::kv::BlockTableDiff> diffs) override {
        return inner_->apply_diffs(diffs);
    }

    [[nodiscard]] const ulie::kv::PageTableMirror& mirror() const noexcept override {
        return inner_->mirror();
    }

    ulie::Result<ulie::scheduler::StepResult> execute(const ulie::scheduler::StepPlan& plan,
                                                      const ulie::scheduler::Scheduler& scheduler,
                                                      const ulie::kv::KvManager& kv) override {
        hook_();
        return inner_->execute(plan, scheduler, kv);
    }

private:
    std::unique_ptr<ulie::engine::ModelRunner> inner_;
    std::function<void()> hook_;
};

TEST_F(TinyEngine, ABurstDuringAStepIsRefusedAtTheDoorNotFailedLater) {
    // Requests that arrive while a step runs: the ones over the limit get kResourceExhausted from
    // submit() (503), and no accepted request may end with an error (500).
    EngineConfig c = small_config();
    c.scheduler.max_num_seqs = 2;
    c.max_waiting = 3;
    const auto reqs = requests(40, 77);
    std::size_t next = 1;
    std::size_t accepted = 1;
    std::size_t refused = 0;
    Engine* engine = nullptr;
    const auto burst = [&] {
        for (int i = 0; i < 8 && next < reqs.size(); ++i, ++next) {
            const ulie::Status s = engine->submit(reqs[next]);
            accepted += s.ok() ? 1U : 0U;
            refused += s.code() == ErrorCode::kResourceExhausted ? 1U : 0U;
        }
    };
    const Engine::RunnerFactory factory = [&](const ulie::engine::RowTable& rows)
        -> ulie::Result<std::unique_ptr<ulie::engine::ModelRunner>> {
        ULIE_ASSIGN_OR_RETURN(
            std::unique_ptr<ulie::engine::CpuModelRunner> r,
            ulie::engine::CpuModelRunner::create(*model_, rows, c.num_blocks, c.block_size));
        return std::unique_ptr<ulie::engine::ModelRunner>(
            std::make_unique<HookedRunner>(std::move(r), burst));
    };
    auto e = Engine::create(
        c, model_->config(), factory, [this](EngineOutput o) { out_.add(o); }, nullptr);
    ASSERT_TRUE(e.ok()) << e.status().to_string();
    engine = e->get();
    ASSERT_TRUE(engine->submit(reqs[0]).ok());
    ASSERT_TRUE(*engine->step());
    EXPECT_EQ(accepted, 5U);  // 2 running and 3 waiting, exactly
    run_to_idle(*engine);
    EXPECT_EQ(accepted + refused, reqs.size());
    EXPECT_EQ(engine->stats().rejected_queue, refused);
    const auto got = out_.snapshot();
    EXPECT_EQ(got.size(), accepted);
    for (const auto& [id, o] : got) {
        EXPECT_NE(o.finish, FinishReason::kError) << id;
    }
}

TEST_F(TinyEngine, KvBudgetRefusesAtTheDoorAndIsGivenBack) {
    // T40: 64 blocks of 4 tokens and a budget of 100%: requests of 32 tokens (8 blocks) are
    // accepted until 64 blocks are spoken for, running or not.
    EngineConfig c = small_config();
    c.admission_kv_percent = 100;
    auto e = make(c);
    ASSERT_NE(e, nullptr);
    EngineRequest r = requests(1, 3)[0];
    r.prompt.assign(20, 7);
    r.params.max_tokens = 12;
    for (int i = 0; i < 8; ++i) {
        r.id = 100 + static_cast<uint64_t>(i);
        ASSERT_TRUE(e->submit(r).ok()) << i;
    }
    EXPECT_EQ(e->stats().kv_blocks_reserved, 64);
    r.id = 200;
    const ulie::Status full = e->submit(r);
    EXPECT_EQ(full.code(), ErrorCode::kResourceExhausted);
    EXPECT_NE(full.message().find("KV"), std::string_view::npos) << full.message();
    EXPECT_EQ(e->stats().rejected_kv, 1U);
    EXPECT_EQ(e->stats().rejected_queue, 0U);

    e->cancel(100);  // one leaves the queue: its share is free after the next step
    ASSERT_TRUE(*e->step());
    EXPECT_EQ(e->stats().kv_blocks_reserved, 56);
    EXPECT_TRUE(e->submit(r).ok());
    run_to_idle(*e);
    EXPECT_EQ(e->stats().kv_blocks_reserved, 0);
    const auto got = out_.snapshot();
    for (uint64_t id = 101; id < 108; ++id) {
        EXPECT_EQ(got.at(id).finish, FinishReason::kLength) << id;  // accepted means served
    }
}

TEST_F(TinyEngine, KvBudgetCountsOneRequestAsAQuarterOfThePoolAtMost) {
    EngineConfig c = small_config();
    c.num_blocks = 16;
    c.admission_kv_percent = 100;
    auto e = make(c);
    ASSERT_NE(e, nullptr);
    EngineRequest r = requests(1, 3)[0];
    r.prompt.assign(8, 7);
    r.params.max_tokens = 52;  // 15 of the 16 blocks
    for (uint64_t i = 0; i < 4; ++i) {
        r.id = 100 + i;
        EXPECT_TRUE(e->submit(r).ok()) << i;  // each counts as 4 blocks
    }
    r.id = 200;
    EXPECT_EQ(e->submit(r).code(), ErrorCode::kResourceExhausted);

    // A request no empty pool could hold is the caller's error, not a busy server.
    r.n = 4;
    r.prompt.assign(40, 7);
    r.params.max_tokens = 24;  // 10 shared + 4 * 6 = 34 blocks
    const ulie::Status never = e->submit(r);
    EXPECT_EQ(never.code(), ErrorCode::kInvalidArgument) << never.to_string();
    run_to_idle(*e);
    EXPECT_EQ(e->stats().kv_blocks_reserved, 0);
}

TEST_F(TinyEngine, AdmissionOnAndOffGiveTheSameTokens) {
    // The v0.2 gate's on/off check: admission decides who may enter, never what is generated.
    const auto base = requests(8, 51);
    for (const int64_t percent : {int64_t{0}, int64_t{400}}) {
        EngineConfig c = small_config();
        c.admission_kv_percent = percent;
        auto e = make(c);
        ASSERT_NE(e, nullptr);
        for (EngineRequest r : base) {
            r.id += static_cast<uint64_t>(percent) * 10;
            ASSERT_TRUE(e->submit(r).ok());
        }
        EXPECT_EQ(e->stats().kv_blocks_reserved > 0, percent > 0);
        run_to_idle(*e);
    }
    const auto got = out_.snapshot();
    for (const EngineRequest& r : base) {
        EXPECT_EQ(got.at(r.id).tokens, got.at(r.id + 4000).tokens) << r.id;
    }
    EngineConfig bad = small_config();
    bad.admission_kv_percent = -1;
    EXPECT_EQ(ulie::engine::validate(bad).code(), ErrorCode::kInvalidArgument);
}

TEST_F(TinyEngine, ChunkingOffRefusesRequestsLongerThanTheBudget) {
    EngineConfig off = small_config();  // budget 8
    off.scheduler.enable_chunked_prefill = false;
    auto e = make(off);
    ASSERT_NE(e, nullptr);
    EngineRequest r = requests(1, 3)[0];
    r.prompt.assign(6, 5);
    r.params.max_tokens = 3;                                      // 9 tokens > 8
    EXPECT_EQ(e->submit(r).code(), ErrorCode::kInvalidArgument);  // the server answers 400
    r.params.max_tokens = 2;                                      // 8 tokens fit
    EXPECT_TRUE(e->submit(r).ok());
    run_to_idle(*e);
    EXPECT_EQ(out_.snapshot().at(r.id).finish, FinishReason::kLength);
}

TEST_F(TinyEngine, RecomputePreemptionStillEqualsAlone) {
    EngineConfig c = small_config();
    c.scheduler.admission = AdmissionMode::kRecompute;
    c.scheduler.max_num_batched_tokens = 16;
    c.num_blocks = 12;  // 48 tokens for 4 running requests of up to 32 tokens each
    auto e = make(c);
    ASSERT_NE(e, nullptr);
    auto reqs = requests(6, 2);
    for (auto& r : reqs) {
        r.params.max_tokens = 12;
        ASSERT_TRUE(e->submit(r).ok());
    }
    run_to_idle(*e);
    EXPECT_GT(e->stats().preemptions, 0U) << "the pool was meant to force a preemption";
    expect_equal_alone(reqs);
    EXPECT_EQ(e->stats().kv_blocks_used, 0);
}

// Stands in for an allocation failure inside the forward pass (BLAS or a workspace).
void gemm_out_of_memory(const ulie::cpu::GemmArgs& /*args*/) {
    throw std::bad_alloc();
}

TEST_F(TinyEngine, OutOfMemoryInAStepFailsItsRequestsAndTheEngineGoesOn) {
    std::vector<EngineOutput> finals;
    auto created = Engine::create(
        small_config(), *model_,
        [&finals](EngineOutput o) {
            if (o.finish != FinishReason::kNone) {
                finals.push_back(std::move(o));
            }
        },
        nullptr);
    ASSERT_TRUE(created.ok()) << created.status().to_string();
    Engine& e = **created;
    EngineRequest r = requests(1, 5)[0];

    kernels_.gemm = gemm_out_of_memory;  // the model reads its table through a pointer
    ASSERT_TRUE(e.submit(r).ok());
    run_to_idle(e);  // every step must still return OK
    ASSERT_EQ(finals.size(), 1U);
    EXPECT_EQ(finals[0].finish, FinishReason::kError);
    EXPECT_EQ(finals[0].error.code(), ErrorCode::kResourceExhausted) << finals[0].error.to_string();
    EXPECT_EQ(e.stats().kv_blocks_used, 0);

    kernels_.gemm = ulie::cpu::gemm_blocked;  // memory is back: the same request now runs
    r.id += 1;
    ASSERT_TRUE(e.submit(r).ok());
    run_to_idle(e);
    ASSERT_EQ(finals.size(), 2U);
    EXPECT_NE(finals[1].finish, FinishReason::kError) << finals[1].error.to_string();
    EXPECT_EQ(finals[1].completion_tokens, static_cast<int64_t>(alone(r.prompt, r.params).size()));
    EXPECT_EQ(e.stats().kv_blocks_used, 0);
}

TEST_F(TinyEngine, StopIdFinishesWithStop) {
    auto e = make(small_config());
    ASSERT_NE(e, nullptr);
    EngineRequest r = requests(1, 3)[0];
    const std::vector<int32_t> free_run = alone(r.prompt, r.params);
    ASSERT_GE(free_run.size(), 3U);
    r.params.stop_token_ids = {free_run[2]};  // the third token stops it
    ASSERT_TRUE(e->submit(r).ok());
    run_to_idle(*e);
    const auto got = out_.snapshot().at(r.id);
    EXPECT_EQ(got.finish, FinishReason::kStop);
    EXPECT_EQ(got.finals, 1);
    // Every token up to and including the first occurrence of the stop id.
    std::vector<int32_t> want;
    for (const int32_t t : free_run) {
        want.push_back(t);
        if (t == free_run[2]) {
            break;
        }
    }
    EXPECT_EQ(got.tokens, want);
    EXPECT_EQ(e->stats().kv_blocks_used, 0);
}

TEST_F(TinyEngine, StampsQueuedScheduledAndFirstTokenTimesInOrder) {
    EngineConfig config = small_config();
    config.scheduler.max_num_seqs = 1;  // the second and third requests wait for the first
    auto e = make(config);
    ASSERT_NE(e, nullptr);
    const std::vector<EngineRequest> reqs = requests(3, 4);
    for (const EngineRequest& r : reqs) {
        ASSERT_TRUE(e->submit(r).ok());
    }
    run_to_idle(*e);
    const auto got = out_.snapshot();
    const ulie::engine::Clock::time_point zero{};
    ulie::engine::Clock::time_point previous_first{};
    for (const EngineRequest& r : reqs) {
        const Collected& c = got.at(r.id);
        ASSERT_FALSE(c.tokens.empty());
        EXPECT_TRUE(c.times_stable);
        EXPECT_NE(c.first.queued, zero);
        EXPECT_LE(c.first.queued, c.first.scheduled);
        EXPECT_LE(c.first.scheduled, c.first.first_token);
        // One at a time: each request is scheduled only after the one before it got going.
        EXPECT_GE(c.first.scheduled, previous_first);
        previous_first = c.first.first_token;
    }
}

TEST_F(TinyEngine, BurstFillsFreeSlotsThenTheQueue) {
    EngineConfig config = small_config();
    config.scheduler.max_num_seqs = 2;
    config.max_waiting = 2;
    auto e = make(config);
    ASSERT_NE(e, nullptr);
    const std::vector<EngineRequest> reqs = requests(5, 5);
    // A burst before any step: two take the free slots, two wait, the fifth is refused.
    for (std::size_t i = 0; i < 4; ++i) {
        ASSERT_TRUE(e->submit(reqs[i]).ok()) << i;
    }
    EXPECT_EQ(e->submit(reqs[4]).code(), ErrorCode::kResourceExhausted);
    run_to_idle(*e);
    EXPECT_EQ(out_.snapshot().size(), 4U);
}

TEST_F(TinyEngine, CancelAtRandomStepsGivesEverythingBack) {
    for (uint32_t seed = 1; seed <= 5; ++seed) {
        Outputs fresh;
        EngineConfig config = small_config();
        config.admission_kv_percent = 1000;  // T40: never full here; the charges must balance
        auto created =
            Engine::create(config, *model_, [&fresh](EngineOutput o) { fresh.add(o); }, nullptr);
        ASSERT_TRUE(created.ok());
        Engine& e = **created;
        auto reqs = requests(12, 10 + seed);
        for (std::size_t i = 0; i < reqs.size(); i += 3) {
            reqs[i].n = 2 + static_cast<int32_t>(i % 2);  // ST3: some requests have choices
        }
        for (const auto& r : reqs) {
            ASSERT_TRUE(e.submit(r).ok());
        }
        std::mt19937 rng(seed);
        std::map<uint64_t, bool> cancelled;
        for (int step = 0; step < 10000; ++step) {
            if (rng() % 3 == 0) {
                const uint64_t id = reqs[rng() % reqs.size()].id;
                e.cancel(id);
                cancelled[id] = true;
            }
            auto ran = e.step();
            ASSERT_TRUE(ran.ok()) << ran.status().to_string();
            ASSERT_TRUE(e.check_invariants().ok()) << e.check_invariants().to_string();
            if (!*ran) {
                break;
            }
        }
        const auto got = fresh.snapshot();
        for (const auto& r : reqs) {
            for (int32_t choice = 0; choice < r.n; ++choice) {
                const Collected& c = got.at(choice_key(r.id, choice));
                EXPECT_EQ(c.finals, 1) << "seed " << seed << " request " << r.id;
                if (c.finish == FinishReason::kAbort) {
                    EXPECT_TRUE(cancelled.contains(r.id));
                    EXPECT_LE(c.completion, r.params.max_tokens);
                } else {
                    EXPECT_EQ(c.finish, FinishReason::kLength);
                    EXPECT_EQ(c.tokens.size(), static_cast<std::size_t>(r.params.max_tokens));
                }
            }
        }
        EXPECT_EQ(e.stats().kv_blocks_used, 0) << "seed " << seed;
        EXPECT_EQ(e.stats().kv_blocks_reserved, 0) << "seed " << seed;
        EXPECT_EQ(e.stats().running + e.stats().waiting, 0U);
    }
}

TEST_F(TinyEngine, ThreadedEngineServesConcurrentSubmitters) {
    auto e = make(small_config());
    ASSERT_NE(e, nullptr);
    e->start();
    const auto reqs = requests(12, 4);
    std::vector<std::thread> clients;
    for (std::size_t t = 0; t < 4; ++t) {
        clients.emplace_back([&, t] {
            for (std::size_t i = t; i < reqs.size(); i += 4) {
                EXPECT_TRUE(e->submit(reqs[i]).ok());
                (void)e->stats();
            }
        });
    }
    for (auto& c : clients) {
        c.join();
    }
    ASSERT_TRUE(out_.wait_finished(reqs.size(), std::chrono::seconds(60)));
    EXPECT_TRUE(e->shutdown(std::chrono::milliseconds(5000)));
    expect_equal_alone(reqs);
    EXPECT_EQ(e->submit(reqs[0]).code(), ErrorCode::kCancelled);
}

TEST_F(TinyEngine, ShutdownCancelsWhatIsLeft) {
    auto e = make(small_config());
    ASSERT_NE(e, nullptr);
    e->start();
    auto reqs = requests(2, 5);
    for (auto& r : reqs) {
        r.params.max_tokens = 40;
        ASSERT_TRUE(e->submit(r).ok());
    }
    e->shutdown(std::chrono::milliseconds(0));
    ASSERT_TRUE(out_.wait_finished(2, std::chrono::seconds(10)));
    for (const auto& [id, c] : out_.snapshot()) {
        EXPECT_EQ(c.finals, 1) << id;
        EXPECT_TRUE(c.finish == FinishReason::kAbort || c.finish == FinishReason::kLength) << id;
    }
}

TEST_F(TinyEngine, RefusesBadConfigsAndRequests) {
    EngineConfig deep = small_config();
    deep.loop_depth = 2;
    EXPECT_EQ(ulie::engine::validate(deep).code(), ErrorCode::kUnsupported);
    EngineConfig no_blocks = small_config();
    no_blocks.num_blocks = 0;
    EXPECT_EQ(ulie::engine::validate(no_blocks).code(), ErrorCode::kInvalidArgument);

    EngineConfig c = small_config();
    c.scheduler.max_num_seqs = 1;
    c.max_waiting = 2;  // one free slot plus two waiting: the fourth request is refused
    auto e = make(c);
    ASSERT_NE(e, nullptr);
    EngineRequest good = requests(1, 6)[0];
    EngineRequest empty = good;
    empty.prompt.clear();
    EXPECT_EQ(e->submit(empty).code(), ErrorCode::kInvalidArgument);
    EngineRequest bad_id = good;
    bad_id.prompt = {48};
    EXPECT_EQ(e->submit(bad_id).code(), ErrorCode::kInvalidArgument);
    EngineRequest too_long = good;
    too_long.params.max_tokens = 64;
    EXPECT_EQ(e->submit(too_long).code(), ErrorCode::kInvalidArgument);
    EngineRequest bad_temp = good;
    bad_temp.params.temperature = -1.0F;
    EXPECT_EQ(e->submit(bad_temp).code(), ErrorCode::kInvalidArgument);

    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(e->submit(good).ok()) << i;
        good.id += 1;
    }
    EXPECT_EQ(e->submit(good).code(), ErrorCode::kResourceExhausted);
    e->begin_drain();
    EXPECT_EQ(e->submit(good).code(), ErrorCode::kCancelled);
    run_to_idle(*e);  // the three accepted requests still finish
    EXPECT_EQ(out_.snapshot().size(), 3U);
}

}  // namespace
