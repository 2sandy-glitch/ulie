// SPDX-License-Identifier: Apache-2.0
// ops_registry.cpp: caps checks, the fallback chain walk with its log lines, ULIE_FORCE_IMPL
// parsing and the dtype check at load.

#include "ops_registry.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ops/device.h"
#include "ops/op_kind.h"
#include "ops/simd_level.h"
#include "ulie/dtype.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::ops {

namespace {

constexpr std::string_view kModule = "ops";

std::string cc_text(int cc) {
    return std::to_string(cc / 10) + "." + std::to_string(cc % 10);
}

std::string kib_text(uint64_t bytes) {
    return std::to_string(bytes / 1024) + " KiB";
}

std::string join_skipped(const std::vector<SkippedImpl>& skipped) {
    std::string out;
    for (const SkippedImpl& s : skipped) {
        out += out.empty() ? "" : "; ";
        out += s.impl + ": " + s.reason;
    }
    return out;
}

const ForcedImpl* find_forced(std::span<const ForcedImpl> forced, OpKind op) {
    const auto it = std::ranges::find_if(forced, [op](const ForcedImpl& f) { return f.op == op; });
    return it == forced.end() ? nullptr : &*it;
}

std::string names_of(std::span<const OpImpl> chain) {
    std::string out;
    for (const OpImpl& impl : chain) {
        out += out.empty() ? "" : ", ";
        out += impl.name;
    }
    return out;
}

void log_choice(const SelectOptions& options, const DeviceCaps& caps, std::string_view device_id,
                DType dtype, const Selection& s) {
    Logger* log = options.logger;
    if (log == nullptr) {
        return;
    }
    const LogLevel level = s.fell_back ? LogLevel::kWarn : LogLevel::kInfo;
    const std::string op(op_kind_name(s.op));
    if (caps.kind == DeviceKind::kCpu) {
        log->log(level, kModule, "kernel selected",
                 {{"op", op},
                  {"device", std::string(device_id)},
                  {"dtype", std::string(dtype_name(dtype))},
                  {"variant", std::string(s.impl)},
                  {"wanted", s.wanted},
                  {"reason", s.reason},
                  {"skipped", join_skipped(s.skipped)},
                  {"cpu_features", caps.cpu_features}});
    } else {
        log->log(level, kModule, "kernel selected",
                 {{"op", op},
                  {"device", std::string(device_id)},
                  {"dtype", std::string(dtype_name(dtype))},
                  {"variant", std::string(s.impl)},
                  {"wanted", s.wanted},
                  {"reason", s.reason},
                  {"skipped", join_skipped(s.skipped)},
                  {"arch", caps.arch}});
    }
}

// The hardware side of a dtype request on a GPU; "" when the device has it.
std::string dtype_hardware_gap(const DeviceCaps& caps, DType dtype) {
    if (caps.kind == DeviceKind::kCpu) {
        return {};  // the CPU path converts on load; the registry check decides
    }
    if (dtype == DType::kBF16 && !caps.bf16) {
        return "the device has no BF16 support";
    }
    if (dtype == DType::kF16 && !caps.fp16) {
        return "the device has no FP16 support";
    }
    return {};
}

// "" when every op in `ops` has an implementation of `dtype` this device can run, else why not.
std::string dtype_gap(const OpsRegistry& registry, const DeviceCaps& caps, DType dtype,
                      std::span<const OpKind> ops) {
    if (std::string hw = dtype_hardware_gap(caps, dtype); !hw.empty()) {
        return hw;
    }
    for (const OpKind op : ops) {
        const std::vector<OpImpl> chain = registry.chain(op, caps.kind, dtype);
        const bool runnable = std::ranges::any_of(
            chain, [&](const OpImpl& impl) { return missing_caps(impl.needs, caps).empty(); });
        if (!runnable) {
            return "op " + std::string(op_kind_name(op)) + " has no " +
                   std::string(dtype_name(dtype)) + " implementation that runs on this device";
        }
    }
    return {};
}

}  // namespace

std::string missing_caps(const ImplNeeds& needs, const DeviceCaps& caps) {
    if (!caps.simd.has(needs.simd)) {
        return "cpu lacks " + std::string(simd_level_name(needs.simd));
    }
    const int cc = (caps.cc_major * 10) + caps.cc_minor;
    if (needs.min_cc > 0 && (caps.kind != DeviceKind::kCuda || cc < needs.min_cc)) {
        return "needs compute capability " + cc_text(needs.min_cc) + ", device has " +
               (caps.kind == DeviceKind::kCuda ? cc_text(cc) : std::string("none"));
    }
    if (needs.warp_size != 0 && needs.warp_size != caps.warp_size) {
        return "needs warp size " + std::to_string(needs.warp_size) + ", device has " +
               std::to_string(caps.warp_size);
    }
    if (needs.smem_per_block > caps.smem_per_block) {
        return "needs " + kib_text(needs.smem_per_block) + " shared memory per block, device has " +
               kib_text(caps.smem_per_block);
    }

    struct Flag {
        bool needed;
        bool present;
        std::string_view name;
    };

    const std::array<Flag, 5> flags = {{
        {.needed = needs.fp16, .present = caps.fp16, .name = "fp16"},
        {.needed = needs.bf16, .present = caps.bf16, .name = "bf16"},
        {.needed = needs.int8_dot, .present = caps.int8_dot, .name = "int8 dot"},
        {.needed = needs.fp8, .present = caps.fp8, .name = "fp8"},
        {.needed = needs.tensor_cores, .present = caps.tensor_cores, .name = "tensor cores"},
    }};

    for (const auto& flag : flags) {
        if (flag.needed && !flag.present) {
            return "device lacks " + std::string(flag.name);
        }
    }
    return {};
}

Result<std::vector<ForcedImpl>> parse_force_impl(std::string_view text) {
    std::vector<ForcedImpl> out;
    bool more = !text.empty();
    while (more) {
        const size_t comma = text.find(',');
        const std::string_view item = text.substr(0, comma);
        more = comma != std::string_view::npos;  // a trailing ',' leaves an empty, bad item
        text = more ? text.substr(comma + 1) : std::string_view();
        const size_t colon = item.find(':');
        if (colon == std::string_view::npos || colon == 0 || colon + 1 == item.size()) {
            return Status::invalid_argument("force-impl entry \"" + std::string(item) +
                                            "\" must be op:impl, for example gemm:blocked");
        }
        const std::string_view op_name = item.substr(0, colon);
        const auto* const op =
            std::ranges::find_if(kAllOpKinds, [&](OpKind k) { return op_kind_name(k) == op_name; });
        if (op == kAllOpKinds.end()) {
            std::string names;
            for (const OpKind k : kAllOpKinds) {
                names += names.empty() ? "" : ", ";
                names += op_kind_name(k);
            }
            return Status::invalid_argument("force-impl: unknown op \"" + std::string(op_name) +
                                            "\"; ops are " + names);
        }
        if (find_forced(out, *op) != nullptr) {
            return Status::invalid_argument("force-impl names op \"" + std::string(op_name) +
                                            "\" twice");
        }
        out.push_back({.op = *op, .impl = std::string(item.substr(colon + 1))});
    }
    return out;
}

Result<Selection> select_chain(OpKind op, std::span<const OpImpl> chain, const DeviceCaps& caps,
                               std::string_view device_id, const SelectOptions& options) {
    const bool cpu = caps.kind == DeviceKind::kCpu;
    const std::string_view where = cpu ? "this CPU" : "this device";
    Selection s;
    s.op = op;
    s.reason = "best variant " + std::string(where) + " supports";

    // ULIE_FORCE_IMPL first: it wins over ULIE_CPU_SIMD for its op.
    std::optional<size_t> forced_index;
    const ForcedImpl* forced = find_forced(options.forced_impls, op);
    std::optional<SimdLevel> forced_simd;
    if (forced != nullptr) {
        s.wanted = forced->impl;
        const auto it =
            std::ranges::find_if(chain, [&](const OpImpl& i) { return i.name == forced->impl; });
        if (it == chain.end()) {
            s.fell_back = true;
            s.reason = "forced impl " + forced->impl + " does not exist for " +
                       std::string(op_kind_name(op)) + " on " + std::string(device_id) +
                       " (available: " + names_of(chain) +
                       "); fell back to the best supported variant";
        } else if (const std::string miss = missing_caps(it->needs, caps); !miss.empty()) {
            s.fell_back = true;
            s.reason = "forced impl " + forced->impl + " cannot run on " + std::string(device_id) +
                       " (" + miss + "); fell back to the best supported variant";
        } else {
            forced_index = static_cast<size_t>(it - chain.begin());
            s.reason = "forced by ULIE_FORCE_IMPL";
        }
    } else if (options.forced_simd.has_value() && cpu) {
        s.wanted = simd_level_name(*options.forced_simd);
        if (caps.simd.has(*options.forced_simd)) {
            forced_simd = options.forced_simd;
        } else {
            s.fell_back = true;
            s.reason = "requested " + s.wanted +
                       " is not supported by this CPU; fell back to the best supported variant";
        }
    }

    bool chosen = false;
    for (size_t i = 0; i < chain.size() && !chosen; ++i) {
        const OpImpl& impl = chain[i];
        std::string skip;
        if (forced_index.has_value()) {
            if (i < *forced_index) {
                skip = "forced to " + forced->impl + " by ULIE_FORCE_IMPL";
            }
        } else if (std::string miss = missing_caps(impl.needs, caps); !miss.empty()) {
            skip = std::move(miss);
        } else if (forced_simd.has_value() && impl.needs.simd != SimdLevel::kScalar &&
                   impl.needs.simd != *forced_simd) {
            skip = "forced to " + s.wanted;
        }
        if (!skip.empty()) {
            if (options.logger != nullptr) {
                options.logger->debug(kModule, "kernel skipped",
                                      {{"op", std::string(op_kind_name(op))},
                                       {"device", std::string(device_id)},
                                       {"variant", std::string(impl.name)},
                                       {"reason", skip}});
            }
            s.skipped.push_back({.impl = std::string(impl.name), .reason = std::move(skip)});
            continue;
        }
        s.index = i;
        s.impl = impl.name;
        chosen = true;
        if (forced_simd.has_value() && impl.needs.simd != *forced_simd) {
            s.reason = "forced by ULIE_CPU_SIMD; op has no " + s.wanted + " variant";
        } else if (forced_simd.has_value()) {
            s.reason = "forced by ULIE_CPU_SIMD";
        }
    }
    if (!chosen) {
        const std::string detail = join_skipped(s.skipped);
        return Status::unsupported(
            "no implementation of " + std::string(op_kind_name(op)) + " runs on " +
            std::string(device_id) +
            (detail.empty() ? std::string(" (none registered)") : " (" + detail + ")"));
    }
    log_choice(options, caps, device_id, chain[s.index].dtype, s);
    return s;
}

void OpsRegistry::add(const OpImpl& impl) {
    entries_.push_back(impl);
}

std::vector<OpImpl> OpsRegistry::chain(OpKind op, DeviceKind device, DType dtype) const {
    std::vector<OpImpl> out;
    for (const OpImpl& e : entries_) {
        if (e.op == op && e.device == device && e.dtype == dtype) {
            out.push_back(e);
        }
    }
    std::ranges::stable_sort(out, [](const OpImpl& a, const OpImpl& b) { return a.rank < b.rank; });
    return out;
}

Result<Selection> OpsRegistry::select(OpKind op, DType dtype, const Device& device,
                                      const SelectOptions& options) const {
    return select(op, dtype, device.caps(), device.id(), options);
}

Result<Selection> OpsRegistry::select(OpKind op, DType dtype, const DeviceCaps& caps,
                                      std::string_view device_id,
                                      const SelectOptions& options) const {
    const std::vector<OpImpl> impls = chain(op, caps.kind, dtype);
    if (impls.empty()) {
        return Status::unsupported("no " + std::string(dtype_name(dtype)) + " implementation of " +
                                   std::string(op_kind_name(op)) + " is registered for " +
                                   std::string(device_kind_name(caps.kind)) + " devices");
    }
    return select_chain(op, impls, caps, device_id, options);
}

Result<DType> resolve_dtype(const OpsRegistry& registry, const DeviceCaps& caps,
                            std::string_view device_id, std::optional<DType> requested,
                            std::span<const OpKind> ops, Logger* logger) {
    const std::string device(device_id);
    const std::string arch = caps.arch.empty() ? "" : " (" + caps.arch + ")";
    const bool gpu = caps.kind != DeviceKind::kCpu;
    constexpr DType kGpuOrder[] = {DType::kBF16, DType::kF16, DType::kF32};
    constexpr DType kCpuOrder[] = {DType::kF32};
    const std::span<const DType> order =
        gpu ? std::span<const DType>(kGpuOrder) : std::span<const DType>(kCpuOrder);

    std::string usable;  // dtypes this device runs, for the error message
    for (const DType d : order) {
        if (dtype_gap(registry, caps, d, ops).empty()) {
            usable += usable.empty() ? "" : ", ";
            usable += dtype_name(d);
        }
    }

    if (requested.has_value()) {
        const std::string gap = dtype_gap(registry, caps, *requested, ops);
        if (!gap.empty()) {
            const std::string name(dtype_name(*requested));
            std::string advice;
            if (usable.empty()) {
                advice = "this device runs no dtype for these ops yet; use another device.";
            } else if (usable.find(',') == std::string::npos) {
                advice = "this device runs " + usable + " only. Use --dtype auto or --dtype " +
                         usable + ".";
            } else {
                advice = "this device runs " + usable + ". Use --dtype auto or one of those.";
            }
            return Status::unsupported("dtype " + name + " is not supported on " + device + arch +
                                       ": " + gap + "; " + advice);
        }
        if (logger != nullptr) {
            logger->info(kModule, "dtype selected",
                         {{"device", device},
                          {"dtype", std::string(dtype_name(*requested))},
                          {"requested", std::string(dtype_name(*requested))}});
        }
        return *requested;
    }

    std::string first_gap;
    for (const DType d : order) {
        const std::string gap = dtype_gap(registry, caps, d, ops);
        if (gap.empty()) {
            if (logger != nullptr) {
                logger->info(kModule, "dtype selected",
                             {{"device", device},
                              {"dtype", std::string(dtype_name(d))},
                              {"requested", "auto"},
                              {"skipped", first_gap}});
            }
            return d;
        }
        first_gap += first_gap.empty() ? "" : "; ";
        first_gap += std::string(dtype_name(d)) + ": " + gap;
    }
    return Status::unsupported("no dtype runs on " + device + arch + ": " + first_gap);
}

}  // namespace ulie::ops
