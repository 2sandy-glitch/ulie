// SPDX-License-Identifier: Apache-2.0
// gemm_blas.cpp: the GEMM op through cblas_sgemm (OpenBLAS, Accelerate or another CBLAS), when
// the build found one (ULIE_HAVE_BLAS=1, set by src/backends/cpu/CMakeLists.txt).

#include <climits>
#include <cstddef>
#include <string_view>

#include "backends/cpu/cpu_kernels.h"
#include "backends/cpu/gemm/gemm_check.h"
#include "ulie/check.h"

#if ULIE_HAVE_BLAS
// The one CBLAS function ULIE uses, declared here rather than through a vendor header: OpenBLAS,
// Accelerate and MKL ship cblas.h under different names and paths, but all export this C symbol
// with this signature (the CBLAS enums are int-sized; 101 = CblasRowMajor, 111 = CblasNoTrans,
// 112 = CblasTrans). CMake checks that the found library links it before setting ULIE_HAVE_BLAS.
extern "C" void cblas_sgemm(int order, int trans_a, int trans_b, int m, int n, int k, float alpha,
                            const float* a, int lda, const float* b, int ldb, float beta, float* c,
                            int ldc);
#endif

namespace ulie::cpu {

namespace {

#if ULIE_HAVE_BLAS
constexpr int kCblasRowMajor = 101;
constexpr int kCblasNoTrans = 111;
constexpr int kCblasTrans = 112;

int to_blas_int(size_t value) {
    ULIE_CHECK(value <= static_cast<size_t>(INT_MAX), "gemm (blas): size does not fit in int");
    return static_cast<int>(value);
}

void gemm_blas(const GemmArgs& g) {
    detail::check_gemm_args(g);
    if (g.m == 0 || g.n == 0) {
        return;
    }
    if (g.k == 0) {
        detail::gemm_scale_c(g);  // BLAS would do the same; skip the call with k == 0
        return;
    }
    cblas_sgemm(kCblasRowMajor, g.trans_a ? kCblasTrans : kCblasNoTrans,
                g.trans_b ? kCblasTrans : kCblasNoTrans, to_blas_int(g.m), to_blas_int(g.n),
                to_blas_int(g.k), g.alpha, g.a, to_blas_int(g.lda), g.b, to_blas_int(g.ldb), g.beta,
                g.c, to_blas_int(g.ldc));
}
#endif

}  // namespace

GemmFn blas_gemm() noexcept {
#if ULIE_HAVE_BLAS
    return gemm_blas;
#else
    return nullptr;
#endif
}

std::string_view blas_name() noexcept {
#if ULIE_HAVE_BLAS
    return ULIE_BLAS_NAME;  // the BLA_VENDOR CMake matched, for example "OpenBLAS"
#else
    return "none";
#endif
}

}  // namespace ulie::cpu
