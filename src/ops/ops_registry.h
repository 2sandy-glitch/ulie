// SPDX-License-Identifier: Apache-2.0
// ops/ops_registry.h: layer 2 of the backend contract (ADR-0005): op implementations with the
// caps they need, the fallback chain walk per device, ULIE_FORCE_IMPL and the dtype check at load.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ops/device.h"
#include "ops/op_kind.h"
#include "ops/simd_level.h"
#include "ulie/dtype.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::ops {

// What an implementation needs from the device. The defaults need nothing, so a generic kernel
// (the floor of every chain) leaves them all at their defaults.
struct ImplNeeds {
    SimdLevel simd = SimdLevel::kScalar;  // CPU: the SIMD level it uses
    int min_cc = 0;                       // CUDA: compute capability * 10 (80 = sm_80); 0: any
    uint32_t warp_size = 0;               // GPU: 32 or 64 when the kernel is built for one; 0: any
    uint64_t smem_per_block = 0;          // GPU: shared memory per block in bytes; 0: any
    bool fp16 = false;
    bool bf16 = false;
    bool int8_dot = false;
    bool fp8 = false;
    bool tensor_cores = false;
};

// Rank of an implementation in its chain (docs/design/README.md section 4.3). Lower is preferred;
// entries with equal rank keep the order they were added in.
inline constexpr int kRankFastPath = 1;  // vendor library (BLAS, cuBLAS)
inline constexpr int kRankTuned = 2;     // own tuned kernel (SIMD, tensor cores)
inline constexpr int kRankGeneric = 3;   // own generic kernel; runs on every device of its kind

// The {} on members without a default keep GCC's -Wmissing-field-initializers quiet for
// designated initializers that leave them out; clang-tidy calls them redundant.
// NOLINTBEGIN(readability-redundant-member-init)

// One implementation of an op for one device kind and dtype. The backend keeps the function to
// call; the registry only chooses it by name.
struct OpImpl {
    OpKind op = OpKind::kEmbedding;
    DeviceKind device = DeviceKind::kCpu;
    DType dtype = DType::kF32;
    std::string_view name{};  // "avx2", "blas", "scalar", "wmma": unique per op, device and dtype
    int rank = kRankGeneric;
    ImplNeeds needs{};
};

// Why `caps` cannot run an implementation needing `needs` ("cpu lacks avx512", "device lacks
// bf16", "needs compute capability 8.0, device has 7.5"); "" when it can.
std::string missing_caps(const ImplNeeds& needs, const DeviceCaps& caps);

// One ULIE_FORCE_IMPL entry: run `impl` for `op` wherever the device can.
struct ForcedImpl {
    OpKind op = OpKind::kEmbedding;
    std::string impl{};
};

// Parses ULIE_FORCE_IMPL (the force-impl key): "" or "op:impl[,op:impl...]", for example
// "gemm:blocked,rms_norm:scalar". Op names are those of op_kind_name(). kInvalidArgument for an
// unknown op, an empty name, a missing ':' or the same op twice. Impl names are checked at
// selection, per device, because they differ between backends.
Result<std::vector<ForcedImpl>> parse_force_impl(std::string_view text);

struct SelectOptions {
    std::optional<SimdLevel> forced_simd{};      // ULIE_CPU_SIMD; CPU only
    std::span<const ForcedImpl> forced_impls{};  // ULIE_FORCE_IMPL
    Logger* logger = nullptr;                    // nullptr: no log lines
};

struct SkippedImpl {
    std::string impl{};
    std::string reason{};
};

// NOLINTEND(readability-redundant-member-init)

struct Selection {
    OpKind op = OpKind::kEmbedding;
    size_t index = 0;                  // into the chain that was walked
    std::string_view impl;             // the chosen implementation's name
    std::string wanted = "auto";       // "auto", a forced SIMD level or a forced impl name
    bool fell_back = false;            // something was forced that this device cannot run
    std::string reason;                // why this one
    std::vector<SkippedImpl> skipped;  // better-ranked entries passed over, with reasons
};

// Walks `chain` (best first) for the device `device_id` with `caps` and returns the first
// implementation the device can run, honouring the forced SIMD level and forced impl:
// - Forced impl the device can run: it is chosen; the entries before it are skipped.
// - Forced impl the device cannot run, or that does not exist for this op here: the best
//   supported entry is chosen, fell_back is true, and the choice is logged at warn.
// - Forced SIMD level (CPU) the device supports: entries needing another wide level are skipped
//   (as T10's select_impl). A forced level the device lacks: best entry, fell_back, warn.
// Logs a debug "kernel skipped" line per skipped entry and one "kernel selected" line (op,
// device, dtype, variant, wanted, reason, skipped; cpu_features on CPU) at info, or warn after
// a fallback. kUnsupported (with every entry's reason) when no entry can run.
Result<Selection> select_chain(OpKind op, std::span<const OpImpl> chain, const DeviceCaps& caps,
                               std::string_view device_id, const SelectOptions& options);

// All implementations of all ops. Backends add their entries at start-up (register_*_ops).
class OpsRegistry {
public:
    void add(const OpImpl& impl);

    [[nodiscard]] std::span<const OpImpl> entries() const noexcept { return entries_; }

    // The chain for one op, device kind and dtype, best first (by rank, then insertion order).
    [[nodiscard]] std::vector<OpImpl> chain(OpKind op, DeviceKind device, DType dtype) const;

    // select_chain() over chain(op, device.kind(), dtype). kUnsupported names the op, dtype and
    // device when there is no entry at all.
    [[nodiscard]] Result<Selection> select(OpKind op, DType dtype, const Device& device,
                                           const SelectOptions& options) const;
    [[nodiscard]] Result<Selection> select(OpKind op, DType dtype, const DeviceCaps& caps,
                                           std::string_view device_id,
                                           const SelectOptions& options) const;

private:
    std::vector<OpImpl> entries_;
};

// The dtype a model runs in on one device, checked at load (ADR-0005 and its amendment):
// - An explicit dtype the device hardware lacks (bf16 on sm_75), or that some op in `ops` has no
//   implementation for on this device, is kUnsupported with a message that names the device, the
//   missing support and what to use instead. It is never changed silently.
// - nullopt ("auto"): on a GPU the first of bf16, f16, f32 that passes; on the CPU f32. The choice
//   is logged ("dtype selected").
Result<DType> resolve_dtype(const OpsRegistry& registry, const DeviceCaps& caps,
                            std::string_view device_id, std::optional<DType> requested,
                            std::span<const OpKind> ops, Logger* logger);

}  // namespace ulie::ops
