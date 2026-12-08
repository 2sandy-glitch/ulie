// SPDX-License-Identifier: Apache-2.0
// backends/cpu/cpu_kernels.h: CPU kernels for the Llama-layout forward pass, their scalar
// reference twins, and the per-op dispatch table chosen at start-up.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "ops/op_kind.h"
#include "ops/ops_registry.h"
#include "ulie/env.h"
#include "ulie/log.h"
#include "ulie/status.h"

// Conventions for every kernel here:
// - FP32 buffers on the host, row-major, densely packed unless a leading dimension says otherwise.
//   Weights stored as F16 or BF16 are converted to FP32 rows first (convert_*_to_f32).
// - Sizes are element counts. Pointers may be null only when the matching size is 0.
// - Output buffers may alias inputs only where a comment says so.
// - The *_ref functions are the scalar references (the oracles): plain loops, written to be
//   obviously correct. SIMD variants are reached through CpuKernels and are tested against them.
// - Kernels do not allocate, except gemm_blocked (two packing buffers per call) and the
//   attention kernels (scores and row offsets).
// Misuse that the caller controls (a null pointer with a non-zero size, a leading dimension
// smaller than a row) is a programmer error: the references and the GEMMs stop with ULIE_CHECK;
// the SIMD variants assume valid arguments (shapes are checked once, at model load). Data errors
// (a token id outside the vocabulary, bad model hyper-parameters) return a Status.

namespace ulie::cpu {

// ---- Function types: one per table entry ------------------------------------------------------

// out[i, :] = table[ids[i], :] for i < n_ids. table is [vocab, dim], out is [n_ids, dim].
// kOutOfRange for an id < 0 or >= vocab (out is then partly written).
using EmbeddingFn = Status (*)(const float* table, size_t vocab, size_t dim, const int32_t* ids,
                               size_t n_ids, float* out);

// For each of `rows` rows of length n: y = x / sqrt(mean(x^2) + eps) * w. y may alias x.
using RmsNormFn = void (*)(const float* x, const float* w, float* y, size_t rows, size_t n,
                           float eps);

// Rotary embedding in place, half-rotation ("neox") layout as Llama, Qwen and Mistral use it in
// Hugging Face transformers: x is [n_tokens, n_heads, head_dim]; for pair i < head_dim/2 the
// angle is positions[t] * inv_freq[i] and (x[i], x[i + head_dim/2]) is rotated by it.
using RopeFn = void (*)(float* x, size_t n_tokens, size_t n_heads, size_t head_dim,
                        const int32_t* positions, const float* inv_freq);

// SwiGLU: out = silu(gate) * up = gate / (1 + exp(-gate)) * up. out may alias gate or up.
using SiluMulFn = void (*)(const float* gate, const float* up, float* out, size_t n);

// out = a + b (residual add). out may alias a or b.
using AddFn = void (*)(const float* a, const float* b, float* out, size_t n);

// Softmax of one row in place, numerically stable (subtracts the row maximum).
// Only x[0, valid) takes part (a causal row passes its visible length); x[valid, n) is set to 0.
// mask, if not null, is added to x[0, valid) first (additive mask, -inf hides a position).
// A row with nothing visible (valid == 0, or every visible value -inf) becomes all zeros.
using SoftmaxFn = void (*)(float* x, size_t n, size_t valid, const float* mask);

// C = alpha * op(A) * op(B) + beta * C, row-major, with op(X) = X or X^T (as cblas_sgemm with
// CblasRowMajor). op(A) is m x k, op(B) is k x n, C is m x n. With beta == 0, C is only written
// (NaN in C is not read), as BLAS does.
struct GemmArgs {
    bool trans_a = false;
    bool trans_b = false;
    size_t m = 0;
    size_t n = 0;
    size_t k = 0;
    float alpha = 1.0F;
    const float* a = nullptr;
    size_t lda = 0;  // row stride of A as stored: >= k (no trans) or >= m (trans)
    const float* b = nullptr;
    size_t ldb = 0;  // row stride of B as stored: >= n (no trans) or >= k (trans)
    float beta = 0.0F;
    float* c = nullptr;
    size_t ldc = 0;  // >= n
};

using GemmFn = void (*)(const GemmArgs& args);

// sum(a[i] * b[i]).
using DotFn = float (*)(const float* a, const float* b, size_t n);

// y += alpha * x.
using AxpyFn = void (*)(float alpha, const float* x, float* y, size_t n);

// Index of the largest value; the first one on ties; NaN never wins. 0 for n == 0 or all NaN.
using ArgmaxFn = size_t (*)(const float* x, size_t n);

// ---- Scalar references (always present) -------------------------------------------------------

Status embedding_ref(const float* table, size_t vocab, size_t dim, const int32_t* ids, size_t n_ids,
                     float* out);
void rms_norm_ref(const float* x, const float* w, float* y, size_t rows, size_t n, float eps);
void rope_ref(float* x, size_t n_tokens, size_t n_heads, size_t head_dim, const int32_t* positions,
              const float* inv_freq);
void silu_mul_ref(const float* gate, const float* up, float* out, size_t n);
void add_ref(const float* a, const float* b, float* out, size_t n);
void softmax_ref(float* x, size_t n, size_t valid, const float* mask);
float dot_ref(const float* a, const float* b, size_t n);
void axpy_ref(float alpha, const float* x, float* y, size_t n);
size_t argmax_ref(const float* x, size_t n);

// Naive triple loop (the GEMM oracle; slow).
void gemm_ref(const GemmArgs& g);

// Plain C++ GEMM, blocked for the caches. The GEMM used when no BLAS library is linked.
void gemm_blocked(const GemmArgs& g);

// cblas_sgemm from the BLAS library found at build time, or nullptr when the build has none
// (ULIE_USE_BLAS=OFF or no BLAS found). Sizes must fit in int (ULIE_CHECK).
GemmFn blas_gemm() noexcept;

// Name of the linked BLAS for logs (the CMake BLA_VENDOR it matched, e.g. "OpenBLAS"), or "none".
std::string_view blas_name() noexcept;

// ---- RoPE frequencies -------------------------------------------------------------------------

// Llama 3 "rope_type": "llama3" scaling (Hugging Face _compute_llama3_parameters): long
// wavelengths are divided by `factor`, short ones are kept, the band between is blended.
struct Llama3RopeScaling {
    double factor = 8.0;
    double low_freq_factor = 1.0;
    double high_freq_factor = 4.0;
    double original_max_position_embeddings = 8192.0;
};

// inv_freq[i] = 1 / theta^(2i / head_dim) for i < head_dim / 2, then the Llama 3 scaling if
// `scaling` is not null. Computed in float32 in Hugging Face's operation order (T11: the goldens
// use float32 inv_freq; a double computation differs in the last bit for about a third of them).
// kInvalidArgument for an odd or zero head_dim, theta <= 0, or scaling with factor <= 0,
// original_max_position_embeddings <= 0 or low_freq_factor >= high_freq_factor.
Status rope_inv_freq(size_t head_dim, double theta, const Llama3RopeScaling* scaling,
                     float* inv_freq);

// ---- Dtype conversion -------------------------------------------------------------------------

// Raw BF16 / FP16 bit patterns to float, exact (ulie/dtype.h conversions).
void convert_bf16_to_f32(const uint16_t* in, float* out, size_t n);
void convert_f16_to_f32(const uint16_t* in, float* out, size_t n);

// ---- The dispatch table -----------------------------------------------------------------------

struct CpuFeatures;

// One function pointer per op, chosen once by select_cpu_kernels(). The hot path calls these
// pointers and never checks CPU features again.
struct CpuKernels {
    EmbeddingFn embedding = nullptr;
    RmsNormFn rms_norm = nullptr;
    RopeFn rope = nullptr;
    SiluMulFn silu_mul = nullptr;
    AddFn add = nullptr;
    SoftmaxFn softmax = nullptr;
    GemmFn gemm = nullptr;
    DotFn dot = nullptr;
    AxpyFn axpy = nullptr;
    ArgmaxFn argmax = nullptr;

    // The chosen variant name per op ("avx512", "avx2", "neon", "scalar", "blas", "blocked").
    std::array<std::string_view, ops::kAllOpKinds.size()> variants{};

    [[nodiscard]] std::string_view variant(ops::OpKind op) const noexcept {
        return variants.at(static_cast<size_t>(op));
    }
};

// Builds the table for `features`. simd_request is the ULIE_CPU_SIMD value: "" or "auto" picks the
// best variant per op; "scalar", "avx2", "avx512" or "neon" forces that level where the CPU can
// run it. An unsupported or unknown request falls back to the best variant and logs a warning;
// it never fails. Logs one "cpu features" line and one "kernel selected" line per op to `logger`
// (nullptr: silent).
CpuKernels select_cpu_kernels(const CpuFeatures& features, std::string_view simd_request,
                              Logger* logger);

// The same with ULIE_FORCE_IMPL entries (ops::parse_force_impl). A forced impl the CPU can run is
// used for its op and wins over simd_request there; one it cannot run, or a name the op does not
// have on the CPU, falls back to the best variant with a warning. Never fails.
// NOLINTBEGIN(readability-redundant-member-init): {} for GCC's -Wmissing-field-initializers
struct CpuKernelOptions {
    std::string_view simd_request{};
    std::span<const ops::ForcedImpl> forced_impls{};
    Logger* logger = nullptr;
};

// NOLINTEND(readability-redundant-member-init)

CpuKernels select_cpu_kernels(const CpuFeatures& features, const CpuKernelOptions& options);

// Adds the CPU's FP32 entries (the same chains select_cpu_kernels() walks) to `registry`, for
// `ulie doctor` and the dtype check at load.
void register_cpu_ops(ops::OpsRegistry& registry);

// ULIE_CPU_SIMD from an environment snapshot; "" when unset.
std::string_view simd_request_from_env(const EnvVars& env) noexcept;

// The process-wide table: detect_cpu_features(), ULIE_CPU_SIMD and ULIE_FORCE_IMPL from the
// process environment (a malformed ULIE_FORCE_IMPL is logged and ignored), logged to
// global_logger(). Built on first use (thread-safe), then never changes.
const CpuKernels& cpu_kernels();

// ---- Dense causal attention (reference for one sequence) --------------------------------------

// Grouped-query attention over one sequence, no KV paging (paged attention: paged_kv.h).
// q is [n_q, n_heads, head_dim]; k and v are [n_kv, n_kv_heads, head_dim]; out is
// [n_q, n_heads, head_dim]. Query i sits at position n_kv - n_q + i and sees keys
// 0 .. n_kv - n_q + i (causal; the first n_kv - n_q keys are the cached past). Query head h reads
// KV head h / (n_heads / n_kv_heads). scores = scale * q . k, softmax, then times v.
struct AttentionShape {
    size_t n_q = 0;
    size_t n_kv = 0;
    size_t n_heads = 0;
    size_t n_kv_heads = 0;
    size_t head_dim = 0;
    float scale = 0.0F;  // usually 1 / sqrt(head_dim)
};

// Uses kernels.dot, kernels.softmax and kernels.axpy, one query token at a time (T14: the routine
// the paged attention in paged_kv.h shares, so both give bit-identical output; a row does not
// depend on n_q). Allocates an n_kv score buffer and n_kv row offsets.
// kInvalidArgument for a zero size, n_kv < n_q, or n_heads not a multiple of n_kv_heads.
Status attention_causal(const CpuKernels& kernels, const AttentionShape& shape, const float* q,
                        const float* k, const float* v, float* out);

}  // namespace ulie::cpu
