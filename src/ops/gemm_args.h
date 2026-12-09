// SPDX-License-Identifier: Apache-2.0
// ops/gemm_args.h: the arguments of the GEMM op, shared by every backend. The pointers are in the
// memory of the device that runs it (host memory on the CPU, device memory on a GPU).
#pragma once

#include <cstddef>

namespace ulie::ops {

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

}  // namespace ulie::ops
