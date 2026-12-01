// SPDX-License-Identifier: Apache-2.0
// attention.cpp: dense causal grouped-query attention for one sequence, built from the table's
// GEMM and softmax. The reference for the paged attention of T14; not a fast path.

#include <cstddef>
#include <vector>

#include "cpu_kernels.h"
#include "ulie/check.h"
#include "ulie/status.h"

namespace ulie::cpu {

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
    ULIE_CHECK(kernels.gemm != nullptr && kernels.softmax != nullptr,
               "attention: kernel table not filled");

    const size_t group = s.n_heads / s.n_kv_heads;
    const size_t q_stride = s.n_heads * s.head_dim;      // row stride of q and out
    const size_t kv_stride = s.n_kv_heads * s.head_dim;  // row stride of k and v
    const size_t past = s.n_kv - s.n_q;
    std::vector<float> scores(s.n_q * s.n_kv);

    for (size_t h = 0; h < s.n_heads; ++h) {
        const size_t kv_head = h / group;
        // scores[n_q, n_kv] = scale * Q_h [n_q, d] . K_g^T: strided rows, B transposed.
        GemmArgs qk;
        qk.trans_b = true;
        qk.m = s.n_q;
        qk.n = s.n_kv;
        qk.k = s.head_dim;
        qk.alpha = s.scale;
        qk.a = q + (h * s.head_dim);
        qk.lda = q_stride;
        qk.b = k + (kv_head * s.head_dim);
        qk.ldb = kv_stride;
        qk.beta = 0.0F;
        qk.c = scores.data();
        qk.ldc = s.n_kv;
        kernels.gemm(qk);
        for (size_t i = 0; i < s.n_q; ++i) {
            kernels.softmax(scores.data() + (i * s.n_kv), s.n_kv, past + i + 1, nullptr);
        }
        // out_h [n_q, d] = P [n_q, n_kv] . V_g [n_kv, d].
        GemmArgs pv;
        pv.m = s.n_q;
        pv.n = s.head_dim;
        pv.k = s.n_kv;
        pv.alpha = 1.0F;
        pv.a = scores.data();
        pv.lda = s.n_kv;
        pv.b = v + (kv_head * s.head_dim);
        pv.ldb = kv_stride;
        pv.beta = 0.0F;
        pv.c = out + (h * s.head_dim);
        pv.ldc = q_stride;
        kernels.gemm(pv);
    }
    return {};
}

}  // namespace ulie::cpu
