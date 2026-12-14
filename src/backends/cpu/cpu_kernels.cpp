// SPDX-License-Identifier: Apache-2.0
// cpu_kernels.cpp: builds the CPU dispatch table: one fallback chain per op, walked once by
// ops::select_chain() against the CPU's DeviceCaps, ULIE_CPU_SIMD and ULIE_FORCE_IMPL; the same
// chains are the CPU entries of the ops registry (register_cpu_ops).

#include "cpu_kernels.h"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "backends/cpu/simd/simd_target.h"
#include "cpu_device.h"
#include "cpu_features.h"
#include "kernel_variants.h"
#include "ops/device.h"
#include "ops/op_kind.h"
#include "ops/ops_registry.h"
#include "ops/simd_level.h"
#include "ulie/dtype.h"
#include "ulie/env.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::cpu {

namespace {

using ops::OpKind;
using ops::SimdLevel;

constexpr std::string_view kModule = "backend_cpu";
constexpr std::string_view kSimdEnv = "ULIE_CPU_SIMD";
constexpr std::string_view kForceImplEnv = "ULIE_FORCE_IMPL";

// One implementation of an op: its registry name, the SIMD level it needs, its rank, the function.
template <class Fn>
struct Variant {
    std::string_view name{};  // NOLINT(readability-redundant-member-init): GCC field warning
    SimdLevel needs = SimdLevel::kScalar;
    int rank = ops::kRankGeneric;
    Fn fn = nullptr;
};

template <class Fn>
using Chain = std::vector<Variant<Fn>>;

template <class Fn>
constexpr Variant<Fn> scalar(Fn fn) {
    return {.name = "scalar", .needs = SimdLevel::kScalar, .rank = ops::kRankGeneric, .fn = fn};
}

// Variants best first, the scalar twin (or library-only entry) last.
// NOLINTBEGIN(cppcoreguidelines-macro-usage): the same list for every SIMD op
#if ULIE_CPU_X86_SIMD
#define ULIE_X86_VARIANTS(op)       \
    {.name = "avx512",              \
     .needs = SimdLevel::kAvx512,   \
     .rank = ops::kRankTuned,       \
     .fn = detail::op##_avx512},    \
        {.name = "avx2",            \
         .needs = SimdLevel::kAvx2, \
         .rank = ops::kRankTuned,   \
         .fn = detail::op##_avx2},
#else
#define ULIE_X86_VARIANTS(op)
#endif
#if ULIE_CPU_NEON
#define ULIE_NEON_VARIANTS(op) \
    {.name = "neon", .needs = SimdLevel::kNeon, .rank = ops::kRankTuned, .fn = detail::op##_neon},
#else
#define ULIE_NEON_VARIANTS(op)
#endif
// NOLINTEND(cppcoreguidelines-macro-usage)

// Calls visit(op, chain, member) once per op, where member is the CpuKernels field it fills. The
// one list both select_cpu_kernels() and register_cpu_ops() use.
template <class Visitor>
void visit_chains(Visitor visit) {
    visit(OpKind::kEmbedding, Chain<EmbeddingFn>{scalar<EmbeddingFn>(embedding_ref)},
          &CpuKernels::embedding);
    visit(OpKind::kRope, Chain<RopeFn>{scalar<RopeFn>(rope_ref)}, &CpuKernels::rope);
    visit(OpKind::kArgmax, Chain<ArgmaxFn>{scalar<ArgmaxFn>(argmax_ref)}, &CpuKernels::argmax);
    visit(OpKind::kRmsNorm,
          Chain<RmsNormFn>{ULIE_X86_VARIANTS(rms_norm) ULIE_NEON_VARIANTS(rms_norm)
                               scalar<RmsNormFn>(rms_norm_ref)},
          &CpuKernels::rms_norm);
    visit(OpKind::kSiluMul,
          Chain<SiluMulFn>{ULIE_X86_VARIANTS(silu_mul) ULIE_NEON_VARIANTS(silu_mul)
                               scalar<SiluMulFn>(silu_mul_ref)},
          &CpuKernels::silu_mul);
    visit(OpKind::kAdd,
          Chain<AddFn>{ULIE_X86_VARIANTS(add) ULIE_NEON_VARIANTS(add) scalar<AddFn>(add_ref)},
          &CpuKernels::add);
    visit(OpKind::kSoftmax,
          Chain<SoftmaxFn>{ULIE_X86_VARIANTS(softmax) ULIE_NEON_VARIANTS(softmax)
                               scalar<SoftmaxFn>(softmax_ref)},
          &CpuKernels::softmax);
    visit(OpKind::kDot,
          Chain<DotFn>{ULIE_X86_VARIANTS(dot) ULIE_NEON_VARIANTS(dot) scalar<DotFn>(dot_ref)},
          &CpuKernels::dot);
    visit(OpKind::kAxpy,
          Chain<AxpyFn>{ULIE_X86_VARIANTS(axpy) ULIE_NEON_VARIANTS(axpy) scalar<AxpyFn>(axpy_ref)},
          &CpuKernels::axpy);
    // GEMM: the BLAS library dispatches on the CPU by itself, so it needs only scalar code and
    // stays first even when a SIMD level is forced. The blocked C++ GEMM is the floor.
    Chain<GemmFn> gemm;
    if (const GemmFn blas = blas_gemm(); blas != nullptr) {
        gemm.push_back({.name = "blas", .rank = ops::kRankFastPath, .fn = blas});
    }
    gemm.push_back({.name = "blocked", .rank = ops::kRankGeneric, .fn = gemm_blocked});
    visit(OpKind::kGemm, std::move(gemm), &CpuKernels::gemm);
}

#undef ULIE_X86_VARIANTS
#undef ULIE_NEON_VARIANTS

template <class Fn>
std::vector<ops::OpImpl> to_impls(OpKind op, const Chain<Fn>& chain) {
    std::vector<ops::OpImpl> impls;
    impls.reserve(chain.size());
    for (const Variant<Fn>& v : chain) {
        impls.push_back({.op = op,
                         .device = ops::DeviceKind::kCpu,
                         .dtype = DType::kF32,
                         .name = v.name,
                         .rank = v.rank,
                         .needs = {.simd = v.needs}});
    }
    return impls;
}

std::string_view env_value(const EnvVars& env, std::string_view key) noexcept {
    for (const auto& [name, value] : env) {
        if (name == key) {
            return value;
        }
    }
    return {};
}

}  // namespace

std::string_view simd_request_from_env(const EnvVars& env) noexcept {
    return env_value(env, kSimdEnv);
}

void register_cpu_ops(ops::OpsRegistry& registry) {
    visit_chains([&registry](OpKind op, const auto& chain, auto /*member*/) {
        for (const ops::OpImpl& impl : to_impls(op, chain)) {
            registry.add(impl);
        }
    });
}

CpuKernels select_cpu_kernels(const CpuFeatures& features, std::string_view simd_request,
                              Logger* logger) {
    return select_cpu_kernels(
        features,
        CpuKernelOptions{.simd_request = simd_request, .forced_impls = {}, .logger = logger});
}

CpuKernels select_cpu_kernels(const CpuFeatures& features, const CpuKernelOptions& options) {
    Logger* logger = options.logger;
    const ops::DeviceCaps caps = cpu_device_caps(features);
    ops::SelectOptions select;
    select.forced_impls = options.forced_impls;
    select.logger = logger;

    Result<std::optional<SimdLevel>> request = ops::parse_simd_request(options.simd_request);
    if (request.ok()) {
        select.forced_simd = *request;
    } else if (logger != nullptr) {
        logger->warn(kModule, "unknown ULIE_CPU_SIMD value; choosing the best variant per op",
                     {{"value", std::string(options.simd_request)},
                      {"expected", "auto, scalar, avx2, avx512, neon"}});
    }
    if (logger != nullptr) {
        logger->info(kModule, "cpu features",
                     {{"arch", std::string(features.arch)},
                      {"cpu_features", caps.cpu_features},
                      {"simd_levels", caps.simd.to_string()},
                      {"compiled_levels", compiled_simd_levels().to_string()},
                      {"blas", std::string(blas_name())}});
    }

    CpuKernels t;
    visit_chains([&](OpKind op, const auto& chain, auto member) {
        const std::vector<ops::OpImpl> impls = to_impls(op, chain);
        // Every chain ends in a scalar entry, so a choice always exists.
        const ops::Selection s = ops::select_chain(op, impls, caps, "cpu", select).value();
        t.*member = chain.at(s.index).fn;
        t.variants.at(static_cast<size_t>(op)) = chain.at(s.index).name;
    });
    return t;
}

const CpuKernels& cpu_kernels() {
    static const CpuKernels table = [] {
        const EnvVars env = process_env();
        Logger* log = &global_logger();
        Result<std::vector<ops::ForcedImpl>> forced =
            ops::parse_force_impl(env_value(env, kForceImplEnv));
        if (!forced.ok()) {
            log->warn(kModule, "ignoring ULIE_FORCE_IMPL",
                      {{"reason", std::string(forced.status().message())}});
        }
        const std::vector<ops::ForcedImpl> forced_impls =
            forced.ok() ? *forced : std::vector<ops::ForcedImpl>();
        return select_cpu_kernels(detect_cpu_features(),
                                  CpuKernelOptions{.simd_request = simd_request_from_env(env),
                                                   .forced_impls = forced_impls,
                                                   .logger = log});
    }();
    return table;
}

}  // namespace ulie::cpu
