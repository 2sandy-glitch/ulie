// SPDX-License-Identifier: Apache-2.0
// memory_fit.cpp: the memory check before loading, and the search for settings that fit.

#include "memory_fit.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "memory_plan.h"
#include "ulie/dtype.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models {

namespace {

constexpr uint64_t kMiB = uint64_t{1} << 20U;
constexpr uint64_t kUsefulTokens = 512;  // no option offers less context than this

constexpr uint64_t mib_up(uint64_t bytes) {
    return (bytes + kMiB - 1) / kMiB;
}

int64_t i64(uint64_t n) {
    return static_cast<int64_t>(n);
}

// A dtype as the gpu-weight-dtype and gpu-kv-dtype settings spell it.
std::string setting_name(DType dtype) {
    return dtype == DType::kI8 ? "int8" : std::string(dtype_name(dtype));
}

// The kv-cache-mib that gives this pool.
uint64_t kv_cache_mib(const ModelConfig& config, const MemorySettings& s) {
    return mib_up(s.num_blocks * kv_block_bytes(config, s.kv_dtype, s.block_size));
}

// Weight formats to try, the wanted one first. INT4 and int8 are the smallest already.
std::vector<DType> weight_choices(const MemorySettings& s) {
    if (s.int4 || s.weight_dtype == DType::kI8) {
        return {s.weight_dtype};
    }
    if (s.weight_dtype == DType::kF32) {
        return {DType::kF32, DType::kBF16, DType::kI8};
    }
    return {s.weight_dtype, DType::kI8};
}

std::string needs_text(const MemoryPlan& plan, const MemorySettings& s) {
    const auto mib = [](uint64_t bytes) {
        return std::to_string(mib_up(bytes)) + " MiB";
    };
    return mib(plan.total()) + ": weights " + mib(plan.weights) + " (" +
           (s.int4 ? "int4" : setting_name(s.weight_dtype)) + "), KV cache " + mib(plan.kv) + " (" +
           setting_name(s.kv_dtype) + "), workspace " + mib(plan.workspace);
}

// "gpu-weight-dtype int8, kv-cache-mib 900 (12800 tokens)": what to change, and what it gives.
std::string option_text(const FitOption& option, const MemorySettings& wanted) {
    std::string text;
    const auto change = [&text](std::string_view key, const std::string& value) {
        text += (text.empty() ? "" : ", ") + std::string(key) + " " + value;
    };
    const MemorySettings& s = option.settings;
    if (s.weight_dtype != wanted.weight_dtype) {
        change("gpu-weight-dtype", setting_name(s.weight_dtype));
    }
    if (s.kv_dtype != wanted.kv_dtype) {
        change("gpu-kv-dtype", setting_name(s.kv_dtype));
    }
    if (option.kv_cache_mib != 0) {
        change("kv-cache-mib", std::to_string(option.kv_cache_mib));
    }
    if (s.max_tokens != wanted.max_tokens) {
        change("max-num-batched-tokens", std::to_string(s.max_tokens));
    }
    if (s.max_seqs != wanted.max_seqs) {
        change("max-num-seqs", std::to_string(s.max_seqs));
    }
    return text + " (" + std::to_string(option.tokens()) + " tokens)";
}

Result<std::string> advice(const ModelConfig& config, const MemorySettings& wanted, uint64_t free) {
    ULIE_ASSIGN_OR_RETURN(const std::vector<FitOption> options,
                          options_that_fit(config, wanted, free));
    if (options.empty()) {
        return "no settings leave room for a context of " + std::to_string(kUsefulTokens) +
               " tokens; use a smaller model or a GPU with more memory";
    }
    std::string text = "settings that fit: ";
    for (std::size_t i = 0; i < options.size(); ++i) {
        text += (i == 0 ? "" : "; or ") + option_text(options[i], wanted);
    }
    return text;
}

Status log_plan(const ModelConfig& config, const MemorySettings& s, const MemoryPlan& plan,
                const DeviceMemory& memory, Logger& logger) {
    ULIE_ASSIGN_OR_RETURN(const uint64_t max_mib, largest_kv_cache_mib(config, s, memory.free));
    const uint64_t block = kv_block_bytes(config, s.kv_dtype, s.block_size);
    const uint64_t bs = s.block_size;
    logger.info("models", "memory plan",
                {{"device", memory.device},
                 {"weights_bytes", i64(plan.weights)},
                 {"kv_bytes", i64(plan.kv)},
                 {"workspace_bytes", i64(plan.workspace)},
                 {"total_bytes", i64(plan.total())},
                 {"free_bytes", i64(memory.free)},
                 {"kv_bytes_per_token", i64(block / std::max<uint64_t>(bs, 1))},
                 {"kv_block_size", i64(bs)},
                 {"kv_blocks", i64(s.num_blocks)},
                 {"kv_tokens", i64(s.num_blocks * bs)},
                 {"max_kv_cache_mib", i64(max_mib)},
                 {"max_kv_tokens", i64(with_kv_cache(config, s, max_mib).num_blocks * bs)}});
    return {};
}

}  // namespace

MemorySettings with_kv_cache(const ModelConfig& config, MemorySettings settings, uint64_t mib) {
    const uint64_t block_size = std::max<uint64_t>(settings.block_size, 1);
    const uint64_t block =
        std::max<uint64_t>(kv_block_bytes(config, settings.kv_dtype, settings.block_size), 1);
    uint64_t longest = settings.max_blocks_per_seq;
    if (longest > settings.num_blocks) {
        // The old cache cut it. Without that cut, the model's own limit holds.
        const auto positions = static_cast<uint64_t>(config.max_position_embeddings);
        longest = ((positions + block_size - 1) / block_size) + 1;
    }
    settings.num_blocks = static_cast<std::size_t>(mib * kMiB / block);
    settings.max_blocks_per_seq =
        static_cast<std::size_t>(std::min<uint64_t>(longest, uint64_t{settings.num_blocks} + 1));
    return settings;
}

Result<uint64_t> largest_kv_cache_mib(const ModelConfig& config, const MemorySettings& settings,
                                      uint64_t free) {
    uint64_t fits = 0;
    uint64_t too_large = (free / kMiB) + 1;
    while (too_large - fits > 1) {
        const uint64_t mib = fits + ((too_large - fits) / 2);
        ULIE_ASSIGN_OR_RETURN(const MemoryPlan plan,
                              plan_memory(config, with_kv_cache(config, settings, mib)));
        (plan.in_pages + kDriverReserve <= free ? fits : too_large) = mib;
    }
    return fits;
}

Result<std::vector<FitOption>> options_that_fit(const ModelConfig& config,
                                                const MemorySettings& wanted, uint64_t free) {
    const uint64_t asked_mib = kv_cache_mib(config, wanted);
    std::vector<DType> kv_choices{wanted.kv_dtype};
    if (wanted.kv_dtype != DType::kI8) {
        kv_choices.push_back(DType::kI8);
    }
    std::vector<FitOption> options;
    uint64_t least = std::min(kUsefulTokens, uint64_t{wanted.num_blocks} * wanted.block_size);
    for (const bool small_steps : {false, true}) {
        for (const DType weights : weight_choices(wanted)) {
            for (const DType kv : kv_choices) {
                MemorySettings s = wanted;
                s.weight_dtype = weights;
                s.kv_dtype = kv;
                if (small_steps) {
                    s.max_tokens = std::min<std::size_t>(s.max_tokens, 512);
                    s.max_seqs = std::min<std::size_t>(s.max_seqs, 8);
                }
                ULIE_ASSIGN_OR_RETURN(const uint64_t largest,
                                      largest_kv_cache_mib(config, s, free));
                const bool as_asked = largest >= asked_mib;
                const FitOption option{
                    .settings = with_kv_cache(config, s, as_asked ? asked_mib : largest),
                    .kv_cache_mib = as_asked ? 0 : largest};
                if (option.tokens() > 0 && option.tokens() >= least) {
                    options.push_back(option);
                    least = option.tokens() * 5 / 4;
                }
            }
        }
        if (!options.empty()) {
            break;
        }
    }
    return options;
}

Status check_memory_fit(const ModelConfig& config, const MemorySettings& settings,
                        const DeviceMemory& memory, Logger* logger) {
    ULIE_ASSIGN_OR_RETURN(const MemoryPlan plan, plan_memory(config, settings));
    if (logger != nullptr) {
        ULIE_RETURN_IF_ERROR(log_plan(config, settings, plan, memory, *logger));
    }
    if (plan.total() <= memory.free) {
        return {};
    }
    ULIE_ASSIGN_OR_RETURN(const std::string fixes, advice(config, settings, memory.free));
    const bool over_device = memory.total != 0 && plan.total() > memory.total;
    if (over_device || !memory.try_alloc || !memory.try_alloc(plan.total())) {
        return Status::resource_exhausted(
            memory.device + ": the model does not fit. It needs " + needs_text(plan, settings) +
            ". " + std::to_string(memory.free / kMiB) + " of " +
            std::to_string(memory.total / kMiB) + " MiB are free; " + fixes);
    }
    if (logger != nullptr) {
        logger->warn("models",
                     "the model needs more memory than the driver reports as free; a part of it "
                     "may run from system memory, which is several times slower",
                     {{"device", memory.device},
                      {"needs", needs_text(plan, settings)},
                      {"free_bytes", i64(memory.free)},
                      {"hint", fixes}});
    }
    return {};
}

Status explain_out_of_memory(Status status, const ModelConfig& config,
                             const MemorySettings& settings, const DeviceMemory& memory) {
    if (status.code() != ErrorCode::kResourceExhausted) {
        return status;
    }
    const auto plan = plan_memory(config, settings);
    const auto fixes = advice(config, settings, memory.free);
    if (!plan.ok() || !fixes.ok()) {
        return status;
    }
    return Status::resource_exhausted(
        std::string(status.message()) + ". The model needs " + needs_text(*plan, settings) + "; " +
        std::to_string(memory.free / kMiB) + " MiB were free before loading; " + *fixes);
}

}  // namespace ulie::models
