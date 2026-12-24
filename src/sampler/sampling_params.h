// SPDX-License-Identifier: Apache-2.0
// sampler/sampling_params.h: the per-request sampling and stop settings, and their checks.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ulie/status.h"

namespace ulie::sampler {

// Limits checked by validate(). The server (T17) returns 400 with the message.
inline constexpr float kMaxTemperature = 2.0F;      // the OpenAI range is [0, 2]
inline constexpr float kGreedyTemperature = 1e-5F;  // below this, sampling is greedy arg-max
inline constexpr float kMaxLogitBias = 100.0F;      // the OpenAI range is [-100, 100]
inline constexpr int32_t kMaxLogprobs = 20;         // the OpenAI top_logprobs cap
inline constexpr std::size_t kMaxStopStrings = 16;
inline constexpr std::size_t kMaxStopStringBytes = 256;

// One request's settings. Defaults are the OpenAI defaults: temperature 1, no top-k, top-p 1.
struct SamplingParams {
    // 0 (or below kGreedyTemperature) means greedy arg-max, ties to the lowest id. Else logits
    // are divided by it.
    float temperature = 1.0F;
    int32_t top_k = 0;   // keep the k most likely tokens; 0 = off
    float top_p = 1.0F;  // keep the smallest set whose probability reaches top_p; 1 = off
    float min_p = 0.0F;  // drop tokens below min_p * (probability of the most likely); 0 = off
    // The random stream's seed. Empty: resolve_seed() draws one; the engine reports it so the
    // output can be reproduced.
    std::optional<uint64_t> seed;
    int64_t max_tokens = 16;              // tokens to generate at most, >= 1
    std::vector<int32_t> stop_token_ids;  // generation stops on these (not in the output text)
    std::vector<std::string> stop;        // stop strings, matched on decoded text
    bool ignore_eos = false;              // keep generating past the model's EOS ids
    // Added to the logits before temperature (OpenAI logit_bias): {token id, bias}.
    std::vector<std::pair<int32_t, float>> logit_bias;
    // Log-probabilities (sampler/token_logprobs.h). Empty: none. N: the sampled token's, and those
    // of the N best tokens (0 to kMaxLogprobs).
    std::optional<int32_t> logprobs;
};

// Checks every field against the limits above and `vocab_size` (token ids must be below it).
// kInvalidArgument naming the field, the value and the allowed range.
Status validate(const SamplingParams& params, int64_t vocab_size);

// True when sampling is greedy arg-max (temperature 0 or below kGreedyTemperature).
[[nodiscard]] bool is_greedy(const SamplingParams& params) noexcept;

// params.seed if set, else a fresh random seed from std::random_device.
[[nodiscard]] uint64_t resolve_seed(const SamplingParams& params);

}  // namespace ulie::sampler
