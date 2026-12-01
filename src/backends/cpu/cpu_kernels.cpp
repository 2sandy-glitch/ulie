// SPDX-License-Identifier: Apache-2.0
// cpu_kernels.cpp: builds the CPU dispatch table: one fallback chain per op, walked once by
// ops::select_impl() against the detected CPU features and ULIE_CPU_SIMD.

#include "cpu_kernels.h"

#include <cstddef>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "cpu_features.h"
#include "kernel_variants.h"
#include "ops/impl_select.h"
#include "ops/op_kind.h"
#include "ops/simd_level.h"
#include "simd_target.h"
#include "ulie/env.h"
#include "ulie/log.h"

namespace ulie::cpu {

namespace {

using ops::ImplCandidate;
using ops::OpKind;
using ops::SimdLevel;

constexpr std::string_view kModule = "backend_cpu";
constexpr std::string_view kSimdEnv = "ULIE_CPU_SIMD";

template <class Fn>
struct Variant {
    ImplCandidate candidate;
    Fn fn;
};

// Variants best first; the last one must be the scalar (or library-only) entry.
template <class Fn>
Fn pick(OpKind op, std::initializer_list<Variant<Fn>> variants, const ops::SelectContext& ctx,
        CpuKernels& table) {
    std::vector<ImplCandidate> chain;
    chain.reserve(variants.size());
    for (const Variant<Fn>& v : variants) {
        chain.push_back(v.candidate);
    }
    const ops::ImplChoice choice = ops::select_impl(op, chain, ctx);
    table.variants.at(static_cast<size_t>(op)) = choice.name;
    return variants.begin()[choice.index].fn;
}

constexpr ImplCandidate kScalar{.name = "scalar", .needs = SimdLevel::kScalar};
#if ULIE_CPU_X86_SIMD
constexpr ImplCandidate kAvx512{.name = "avx512", .needs = SimdLevel::kAvx512};
constexpr ImplCandidate kAvx2{.name = "avx2", .needs = SimdLevel::kAvx2};
#endif
#if ULIE_CPU_NEON
constexpr ImplCandidate kNeon{.name = "neon", .needs = SimdLevel::kNeon};
#endif

}  // namespace

std::string_view simd_request_from_env(const EnvVars& env) noexcept {
    for (const auto& [name, value] : env) {
        if (name == kSimdEnv) {
            return value;
        }
    }
    return {};
}

CpuKernels select_cpu_kernels(const CpuFeatures& features, std::string_view simd_request,
                              Logger* logger) {
    const std::string feature_text = features.to_string();
    ops::SelectContext ctx;
    ctx.cpu = features.simd_set();
    ctx.cpu_features = feature_text;
    ctx.logger = logger;

    Result<std::optional<SimdLevel>> request = ops::parse_simd_request(simd_request);
    if (request.ok()) {
        ctx.forced = *request;
    } else if (logger != nullptr) {
        logger->warn(kModule, "unknown ULIE_CPU_SIMD value; choosing the best variant per op",
                     {{"value", std::string(simd_request)},
                      {"expected", "auto, scalar, avx2, avx512, neon"}});
    }
    if (logger != nullptr) {
        logger->info(kModule, "cpu features",
                     {{"arch", std::string(features.arch)},
                      {"cpu_features", feature_text},
                      {"simd_levels", ctx.cpu.to_string()},
                      {"compiled_levels", compiled_simd_levels().to_string()},
                      {"blas", std::string(blas_name())}});
    }

    CpuKernels t;
    t.embedding = pick<EmbeddingFn>(OpKind::kEmbedding,
                                    {{.candidate = kScalar, .fn = embedding_ref}}, ctx, t);
    t.rope = pick<RopeFn>(OpKind::kRope, {{.candidate = kScalar, .fn = rope_ref}}, ctx, t);
    t.argmax = pick<ArgmaxFn>(OpKind::kArgmax, {{.candidate = kScalar, .fn = argmax_ref}}, ctx, t);
    t.rms_norm = pick<RmsNormFn>(OpKind::kRmsNorm,
                                 {
#if ULIE_CPU_X86_SIMD
                                     {.candidate = kAvx512, .fn = detail::rms_norm_avx512},
                                     {.candidate = kAvx2, .fn = detail::rms_norm_avx2},
#endif
#if ULIE_CPU_NEON
                                     {kNeon, detail::rms_norm_neon},
#endif
                                     {.candidate = kScalar, .fn = rms_norm_ref}},
                                 ctx, t);
    t.silu_mul = pick<SiluMulFn>(OpKind::kSiluMul,
                                 {
#if ULIE_CPU_X86_SIMD
                                     {.candidate = kAvx512, .fn = detail::silu_mul_avx512},
                                     {.candidate = kAvx2, .fn = detail::silu_mul_avx2},
#endif
#if ULIE_CPU_NEON
                                     {kNeon, detail::silu_mul_neon},
#endif
                                     {.candidate = kScalar, .fn = silu_mul_ref}},
                                 ctx, t);
    t.add = pick<AddFn>(OpKind::kAdd,
                        {
#if ULIE_CPU_X86_SIMD
                            {.candidate = kAvx512, .fn = detail::add_avx512},
                            {.candidate = kAvx2, .fn = detail::add_avx2},
#endif
#if ULIE_CPU_NEON
                            {kNeon, detail::add_neon},
#endif
                            {.candidate = kScalar, .fn = add_ref}},
                        ctx, t);
    t.softmax = pick<SoftmaxFn>(OpKind::kSoftmax,
                                {
#if ULIE_CPU_X86_SIMD
                                    {.candidate = kAvx512, .fn = detail::softmax_avx512},
                                    {.candidate = kAvx2, .fn = detail::softmax_avx2},
#endif
#if ULIE_CPU_NEON
                                    {kNeon, detail::softmax_neon},
#endif
                                    {.candidate = kScalar, .fn = softmax_ref}},
                                ctx, t);
    t.dot = pick<DotFn>(OpKind::kDot,
                        {
#if ULIE_CPU_X86_SIMD
                            {.candidate = kAvx512, .fn = detail::dot_avx512},
                            {.candidate = kAvx2, .fn = detail::dot_avx2},
#endif
#if ULIE_CPU_NEON
                            {kNeon, detail::dot_neon},
#endif
                            {.candidate = kScalar, .fn = dot_ref}},
                        ctx, t);
    t.axpy = pick<AxpyFn>(OpKind::kAxpy,
                          {
#if ULIE_CPU_X86_SIMD
                              {.candidate = kAvx512, .fn = detail::axpy_avx512},
                              {.candidate = kAvx2, .fn = detail::axpy_avx2},
#endif
#if ULIE_CPU_NEON
                              {kNeon, detail::axpy_neon},
#endif
                              {.candidate = kScalar, .fn = axpy_ref}},
                          ctx, t);
    // GEMM: the BLAS library dispatches on the CPU by itself, so it needs only "scalar" here and
    // stays first even when a SIMD level is forced. The blocked C++ GEMM is the floor.
    const GemmFn blas = blas_gemm();
    if (blas != nullptr) {
        t.gemm = pick<GemmFn>(
            OpKind::kGemm,
            {{.candidate = {.name = "blas", .needs = SimdLevel::kScalar}, .fn = blas},
             {.candidate = {.name = "blocked", .needs = SimdLevel::kScalar}, .fn = gemm_blocked}},
            ctx, t);
    } else {
        t.gemm = pick<GemmFn>(
            OpKind::kGemm,
            {{.candidate = {.name = "blocked", .needs = SimdLevel::kScalar}, .fn = gemm_blocked}},
            ctx, t);
    }
    return t;
}

const CpuKernels& cpu_kernels() {
    static const CpuKernels table = [] {
        const EnvVars env = process_env();
        return select_cpu_kernels(detect_cpu_features(), simd_request_from_env(env),
                                  &global_logger());
    }();
    return table;
}

}  // namespace ulie::cpu
