// SPDX-License-Identifier: Apache-2.0
// host_memory_fit.cpp: the memory check of the CPU path before loading.

#include "models/cpu/host_memory_fit.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

#include "backends/cpu/usable_memory.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::cpu {

namespace {

constexpr uint64_t kMiB = uint64_t{1} << 20U;
constexpr uint64_t kMost = std::numeric_limits<uint64_t>::max();

// Left free by the settings ULIE suggests, for the buffers that the plan does not count. Never a
// reason to refuse a model.
constexpr uint64_t kReserve = 256 * kMiB;

// The sizes come from a file that may be hostile, so sums and products stop at the largest number.
uint64_t add(uint64_t a, uint64_t b) {
    return a > kMost - b ? kMost : a + b;
}

uint64_t multiply(uint64_t a, uint64_t b) {
    return b != 0 && a > kMost / b ? kMost : a * b;
}

std::string mib(uint64_t bytes) {
    return std::to_string((bytes / kMiB) + (bytes % kMiB != 0 ? 1 : 0)) + " MiB";
}

int64_t i64(uint64_t n) {
    return static_cast<int64_t>(
        std::min<uint64_t>(n, uint64_t{std::numeric_limits<int64_t>::max()}));
}

std::string free_text(const ulie::cpu::UsableMemory& memory) {
    const std::string free = std::to_string(memory.available / kMiB);
    const std::string total = std::to_string(memory.total / kMiB);
    return memory.in_cgroup
               ? free + " of the " + total + " MiB that this container or service may use are free"
               : free + " of " + total + " MiB are free";
}

std::string other_fix(uint64_t needed, const ulie::cpu::UsableMemory& memory) {
    if (memory.in_cgroup) {
        return "use a smaller model or raise the memory limit";
    }
    return needed > memory.total ? "use a smaller model or a machine with more memory"
                                 : "use a smaller model or free some memory";
}

}  // namespace

uint64_t f32_kv_bytes(const ModelConfig& config, uint64_t tokens) {
    uint64_t bytes = 2 * sizeof(float);  // keys and values
    for (const int64_t n :
         {config.num_hidden_layers, config.num_key_value_heads, config.head_dim}) {
        bytes = multiply(bytes, static_cast<uint64_t>(n));
    }
    return multiply(bytes, tokens);
}

Status check_host_memory(const HostMemoryPlan& plan, const ulie::cpu::UsableMemory& memory,
                         const KvSetting& setting, Logger* logger) {
    const uint64_t needed = add(plan.weights, plan.kv);
    if (logger != nullptr) {
        logger->info("models", "memory plan",
                     {{"device", "cpu"},
                      {"weights_bytes", i64(plan.weights)},
                      {"kv_bytes", i64(plan.kv)},
                      {"total_bytes", i64(needed)},
                      {"free_bytes", i64(memory.available)},
                      {"in_cgroup", memory.in_cgroup}});
        if (memory.available == 0) {
            logger->info("models", "the free memory is unknown here; the memory check is skipped",
                         {{"device", "cpu"}});
        }
    }
    if (memory.available == 0 || needed <= memory.available) {
        return {};
    }
    const uint64_t taken = add(plan.weights, kReserve);
    const uint64_t room = memory.available > taken ? memory.available - taken : 0;
    const std::string fits = setting ? setting(room) : "";
    return Status::resource_exhausted(
        "cpu: the model does not fit. It needs " + mib(needed) + ": weights " + mib(plan.weights) +
        " (f32), KV cache " + mib(plan.kv) + " (f32). " + free_text(memory) + "; " +
        (fits.empty() ? other_fix(needed, memory) : "settings that fit: " + fits));
}

}  // namespace ulie::models::cpu
