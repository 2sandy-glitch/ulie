// SPDX-License-Identifier: Apache-2.0
// ulie/model_registry.h: the architecture registry, from config.json "architectures" to an entry.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "ulie/model_config.h"
#include "ulie/status.h"

// Many architecture strings share one family builder (ADR-0009). An entry is data: the shared
// Llama-layout normaliser reads the switches below, so adding a same-family model is one row in
// src/models/arch_registry.cpp plus a test.

namespace ulie::models {

enum class ArchStatus : uint8_t {
    kSupported = 0,  // loads in this version
    kPlanned = 1,    // known, refused with the version it arrives in
};

// Where the q/k/v/o projection biases come from.
enum class AttentionBiasRule : uint8_t {
    kFromConfig = 0,  // "attention_bias" (default false) switches q, k, v and o bias together
    kAlwaysQkv = 1,   // q, k, v always have a bias, o never (Qwen2/2.5); "attention_bias" ignored
};

struct ArchEntry {
    std::string_view architecture;  // config.json "architectures"[0]
    ArchFamily family = ArchFamily::kLlamaLayout;
    ArchStatus status = ArchStatus::kSupported;
    std::string_view planned_version;  // "v0.2" for kPlanned; empty otherwise
    AttentionBiasRule bias_rule = AttentionBiasRule::kFromConfig;
    bool qk_norm = false;           // q_norm / k_norm weights per layer
    std::string_view weight_names;  // human-readable weight-name map (exact list: model_weights.h)
    std::string_view options;       // config options this entry accepts
};

// Every entry, supported first, in a fixed order.
std::span<const ArchEntry> architecture_entries() noexcept;

// "Qwen3ForCausalLM, Qwen2ForCausalLM, LlamaForCausalLM, MistralForCausalLM" (supported only).
std::string supported_architectures();

// The supported entry for `architecture`. A planned entry is kUnsupported naming the version it
// arrives in; an unknown name is kUnsupported naming it and listing the supported ones.
Result<const ArchEntry*> find_architecture(std::string_view architecture);

}  // namespace ulie::models
