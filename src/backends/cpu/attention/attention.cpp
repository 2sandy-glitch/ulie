// SPDX-License-Identifier: Apache-2.0
// attention.cpp: dense causal grouped-query attention for one sequence, and the per-token routine
// it shares with the paged attention (T14).
//
// T10/T11 built this from two GEMMs per head (Q K^T and P V). T14 changed it to one query token at
// a time (dot, softmax, axpy), because the paged kernel must give bit-identical output and a
// GEMM's summation order is the library's business: OpenBLAS changes it with the matrix shape
// (measured: rows of C = A B differ in the last bits between m = 1..5 and m >= 7), so neither a
// paged kernel nor a different prefill chunking could reproduce it.

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

#include "backends/cpu/attention/attention_row.h"
#include "backends/cpu/cpu_kernels.h"
#include "ulie/check.h"
#include "ulie/status.h"

namespace ulie::cpu {

namespace detail {

void attend_token(const CpuKernels& kernels, const float* q_row, std::size_t visible,
                  const float* k, const float* v, const std::size_t* rows, std::size_t n_heads,
                  std::size_t n_kv_heads, std::size_t head_dim, float scale, float* scores,
                  float* out_row) {
    const std::size_t group = n_heads / n_kv_heads;
    for (std::size_t h = 0; h < n_heads; ++h) {
        const std::size_t kv_off = (h / group) * head_dim;
        const float* q_h = q_row + (h * head_dim);
        for (std::size_t j = 0; j < visible; ++j) {
            scores[j] = scale * kernels.dot(q_h, k + rows[j] + kv_off, head_dim);
        }
        kernels.softmax(scores, visible, visible, nullptr);
        float* out_h = out_row + (h * head_dim);
        std::fill_n(out_h, head_dim, 0.0F);
        for (std::size_t j = 0; j < visible; ++j) {
            kernels.axpy(scores[j], v + rows[j] + kv_off, out_h, head_dim);
        }
    }
}

}  // namespace detail

Status attention_causal(const CpuKernels& kernels, const AttentionShape& s, const float* q,
                        const float* k, const float* v, float* out) {
    if (s.n_q == 0 || s.n_kv == 0 || s.n_heads == 0 || s.n_kv_heads == 0 || s.head_dim == 0) {
        return Status::invalid_argument("attention: every size must be > 0");
    }
    if (s.n_kv < s.n_q) {
        return Status::invalid_argument("attention: n_kv must be >= n_q");
    }
    if (s.n_heads % s.n_kv_heads != 0) {
        return Status::invalid_argument("attention: n_heads must be a multiple of n_kv_heads");
    }
    ULIE_CHECK(q != nullptr && k != nullptr && v != nullptr && out != nullptr,
               "attention: null buffer");
    ULIE_CHECK(kernels.dot != nullptr && kernels.softmax != nullptr && kernels.axpy != nullptr,
               "attention: kernel table not filled");

    const std::size_t q_stride = s.n_heads * s.head_dim;  // row stride of q and out
    const std::size_t kv_stride = s.n_kv_heads * s.head_dim;
    const std::size_t past = s.n_kv - s.n_q;
    // Row offsets of keys 0 .. n_kv - 1: the contiguous cache is one block holding every key.
    std::vector<std::size_t> rows(s.n_kv);
    std::iota(rows.begin(), rows.end(), std::size_t{0});
    for (std::size_t& r : rows) {
        r *= kv_stride;
    }
    std::vector<float> scores(s.n_kv);
    for (std::size_t i = 0; i < s.n_q; ++i) {
        const std::size_t first = first_visible_key(past + i, s.window);
        detail::attend_token(kernels, q + (i * q_stride), past + i + 1 - first, k, v,
                             rows.data() + first, s.n_heads, s.n_kv_heads, s.head_dim, s.scale,
                             scores.data(), out + (i * q_stride));
    }
    return {};
}

}  // namespace ulie::cpu
