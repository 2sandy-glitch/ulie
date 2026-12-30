// SPDX-License-Identifier: Apache-2.0
// models/cpu/host_memory_fit.h: says before the weights are read whether a model fits in the memory
// of this machine, or of the container it runs in, and what to change when it does not (RFC-0009,
// NFR-R01).
#pragma once

#include <cstdint>
#include <functional>
#include <string>

#include "backends/cpu/usable_memory.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::cpu {

// What a model takes on the CPU, in bytes. Its small buffers are not counted.
struct HostMemoryPlan {
    uint64_t weights = 0;  // the FP32 copies: f32_weight_bytes
    uint64_t kv = 0;       // the KV cache: f32_kv_bytes, or the size the user gave it
};

// Bytes of an FP32 KV cache for this many tokens; the largest uint64_t when it is more than that.
uint64_t f32_kv_bytes(const ModelConfig& config, uint64_t tokens);

// Names the setting that keeps the KV cache within `kv_bytes`, for example
// "kv-cache-mib 900 (4112 tokens)"; "" when no setting does.
using KvSetting = std::function<std::string(uint64_t kv_bytes)>;

// The KV cache a command takes, and the setting that makes it smaller (empty: there is none).
struct KvNeed {
    uint64_t bytes = 0;
    KvSetting setting;
};

// Logs the plan ("memory plan"), then refuses a model that does not fit: kResourceExhausted with
// what it needs for what, what is free and what to change. Where the OS does not tell how much is
// free, the check is skipped and a log line says so. `logger` may be nullptr (silent).
Status check_host_memory(const HostMemoryPlan& plan, const ulie::cpu::UsableMemory& memory,
                         const KvSetting& setting, Logger* logger);

}  // namespace ulie::models::cpu
