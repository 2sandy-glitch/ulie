// SPDX-License-Identifier: Apache-2.0
// models/memory_fit.h: says before loading whether a model fits on a device, how much context its
// memory holds, and what to change when it does not fit (T49, D32, NFR-R01). Pure logic: the device
// is described by DeviceMemory, so every case is tested without a GPU.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "memory_plan.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models {

// What the driver takes besides ULIE's buffers: kernel code, the BLAS library, decode graphs. Left
// free by the settings ULIE suggests; never a reason to refuse a model.
inline constexpr uint64_t kDriverReserve = uint64_t{256} << 20U;

// The memory of a device as its driver reports it.
struct DeviceMemory {
    std::string device;  // "cuda:0", for messages
    uint64_t free = 0;   // bytes
    uint64_t total = 0;  // bytes
    // Takes this many bytes from the driver and gives them back; false when it refuses.
    std::function<bool(uint64_t bytes)> try_alloc;
};

// `settings` with a KV cache of kv-cache-mib `mib`. The longest context ends where the cache does.
MemorySettings with_kv_cache(const ModelConfig& config, MemorySettings settings, uint64_t mib);

// The largest kv-cache-mib with which the model fits in `free` bytes, counted in whole pages and
// with kDriverReserve left over; 0 when there is no room.
Result<uint64_t> largest_kv_cache_mib(const ModelConfig& config, const MemorySettings& settings,
                                      uint64_t free);

// Settings that fit where the wanted ones do not.
struct FitOption {
    MemorySettings settings;
    uint64_t kv_cache_mib = 0;  // 0: the cache is as large as asked for

    [[nodiscard]] uint64_t tokens() const noexcept {
        return uint64_t{settings.num_blocks} * settings.block_size;
    }
};

// Options that fit in `free` bytes, the one closest to `wanted` first: a smaller KV cache, an int8
// KV cache, smaller weights. Each holds clearly more context than the ones before it. Smaller steps
// are tried only when nothing else fits. Empty when no option holds a useful context.
Result<std::vector<FitOption>> options_that_fit(const ModelConfig& config,
                                                const MemorySettings& wanted, uint64_t free);

// Logs the plan ("memory plan": what the model needs, the tokens in its KV cache, the most that
// would fit), then refuses a model that cannot fit: kResourceExhausted with what it needs for what,
// what is free and which settings fit.
//
// A model that would fit is never refused. The plan counts only ULIE's own buffers. And `free` is
// not the last word: under WSL2 an idle RTX 3050 (6 GB) reports 735 MiB less than what runs at full
// speed. So a plan over `free` is refused only when it is also over `total`, or when the driver
// itself refuses that much; otherwise a warning is logged, because the driver may also have handed
// out system memory, which is several times slower.
Status check_memory_fit(const ModelConfig& config, const MemorySettings& settings,
                        const DeviceMemory& memory, Logger* logger);

// For an allocation that failed all the same: adds to a kResourceExhausted `status` what the model
// needs and which settings fit. Any other status is returned as it is.
Status explain_out_of_memory(Status status, const ModelConfig& config,
                             const MemorySettings& settings, const DeviceMemory& memory);

}  // namespace ulie::models
