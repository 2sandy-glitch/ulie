// SPDX-License-Identifier: Apache-2.0
// sampling_params.cpp: range checks for SamplingParams and seed resolution.

#include "sampler/sampling_params.h"

#include <cmath>
#include <cstdint>
#include <random>
#include <string>

#include "ulie/status.h"

namespace ulie::sampler {

namespace {

Status bad(const std::string& field, const std::string& value, const std::string& allowed) {
    return Status::invalid_argument("sampling parameter " + field + " = " + value +
                                    " is out of range; allowed: " + allowed);
}

Status check_token_id(const std::string& field, int32_t id, int64_t vocab_size) {
    if (id < 0 || id >= vocab_size) {
        return bad(field, std::to_string(id),
                   "a token id in [0, " + std::to_string(vocab_size) + ")");
    }
    return {};
}

}  // namespace

Status validate(const SamplingParams& p, int64_t vocab_size) {
    if (vocab_size <= 0) {
        return Status::invalid_argument("sampling: vocab_size must be positive, got " +
                                        std::to_string(vocab_size));
    }
    if (!std::isfinite(p.temperature) || p.temperature < 0.0F || p.temperature > kMaxTemperature) {
        return bad("temperature", std::to_string(p.temperature), "[0, 2]; 0 means greedy");
    }
    if (p.top_k < 0) {
        return bad("top_k", std::to_string(p.top_k), "0 (off) or a positive count");
    }
    if (!std::isfinite(p.top_p) || p.top_p <= 0.0F || p.top_p > 1.0F) {
        return bad("top_p", std::to_string(p.top_p), "(0, 1]; 1 means off");
    }
    if (!std::isfinite(p.min_p) || p.min_p < 0.0F || p.min_p > 1.0F) {
        return bad("min_p", std::to_string(p.min_p), "[0, 1]; 0 means off");
    }
    if (p.max_tokens < 1) {
        return bad("max_tokens", std::to_string(p.max_tokens), "1 or more");
    }
    if (p.logprobs.has_value() && (*p.logprobs < 0 || *p.logprobs > kMaxLogprobs)) {
        return bad("logprobs", std::to_string(*p.logprobs), "0 to " + std::to_string(kMaxLogprobs));
    }
    for (const int32_t id : p.stop_token_ids) {
        ULIE_RETURN_IF_ERROR(check_token_id("stop_token_ids", id, vocab_size));
    }
    if (p.stop.size() > kMaxStopStrings) {
        return bad("stop", std::to_string(p.stop.size()) + " strings",
                   "at most " + std::to_string(kMaxStopStrings));
    }
    for (const std::string& s : p.stop) {
        if (s.empty() || s.size() > kMaxStopStringBytes) {
            return bad("stop", "a string of " + std::to_string(s.size()) + " bytes",
                       "1 to " + std::to_string(kMaxStopStringBytes) + " bytes");
        }
    }
    for (const auto& [id, bias] : p.logit_bias) {
        ULIE_RETURN_IF_ERROR(check_token_id("logit_bias", id, vocab_size));
        if (!std::isfinite(bias) || std::fabs(bias) > kMaxLogitBias) {
            return bad("logit_bias[" + std::to_string(id) + "]", std::to_string(bias),
                       "[-100, 100]");
        }
    }
    return {};
}

bool is_greedy(const SamplingParams& params) noexcept {
    return params.temperature < kGreedyTemperature;
}

uint64_t resolve_seed(const SamplingParams& params) {
    if (params.seed.has_value()) {
        return *params.seed;
    }
    std::random_device device;
    return (static_cast<uint64_t>(device()) << 32U) | device();
}

}  // namespace ulie::sampler
