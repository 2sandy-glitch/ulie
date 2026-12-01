// SPDX-License-Identifier: Apache-2.0
// ops/impl_select.h: select_impl(), the fallback chain walk that picks one variant per op.
#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <string_view>

#include "ops/op_kind.h"
#include "ops/simd_level.h"
#include "ulie/log.h"

// The small first version of the ops registry (T10). Each backend lists the variants of an op,
// best first, and calls select_impl() once at start-up; the hot path then calls the chosen
// function pointer and never checks features again (docs/design/modules/ops-registry.md). The
// full OpsRegistry with DeviceCaps and per-dtype entries replaces the caller side in T19; the
// walk and the log lines stay the same.

namespace ulie::ops {

// One variant of an op.
struct ImplCandidate {
    std::string_view name;  // shown in logs: "avx512", "avx2", "neon", "blas", "blocked", "scalar"
    SimdLevel needs = SimdLevel::kScalar;  // the level the CPU must support to run it
};

// What select_impl() needs besides the chain.
struct SelectContext {
    SimdSet cpu;                      // levels this CPU can run
    std::optional<SimdLevel> forced;  // ULIE_CPU_SIMD; nullopt: pick the best
    std::string_view cpu_features;    // for the log line, for example "avx,avx2,fma,f16c"
    Logger* logger = nullptr;         // nullptr: no log lines
};

struct ImplChoice {
    size_t index = 0;        // into the chain
    std::string_view name;   // the chosen candidate's name
    bool fell_back = false;  // a forced level was asked for but this CPU cannot run it
};

// Walks `chain` from the front and returns the first candidate the CPU can run.
// - With a forced level the CPU supports, candidates that need another wide level are skipped,
//   so the op runs its variant for that level if it has one, else the next variant that needs
//   only scalar code (its scalar twin, or a library such as BLAS that dispatches by itself).
// - A forced level the CPU cannot run is ignored: the best variant is chosen, fell_back is true
//   and the choice is logged at warn. ULIE never crashes for a missing fast path (D23).
// Logging: one debug line per skipped candidate ("kernel skipped": op, variant, reason) and one
// line for the choice ("kernel selected": op, variant, wanted, reason, cpu_features), at info,
// or warn when fell_back.
// The chain must not be empty and its last candidate must need kScalar, so a choice always
// exists; breaking that is a programmer error (ULIE_CHECK).
ImplChoice select_impl(OpKind op, std::span<const ImplCandidate> chain, const SelectContext& ctx);

}  // namespace ulie::ops
