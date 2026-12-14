// SPDX-License-Identifier: Apache-2.0
// blas_loader.h: cuBLAS (CUDA build) or hipBLAS (HIP build), opened at run time (RFC-0003).
// The binary never links the vendor BLAS, so it starts on machines without it; GEMM then uses
// ULIE's generic GPU kernel. No vendor headers here: handles and streams are void*.
#pragma once

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ulie::gpu {

using BlasHandle = void*;

// The few BLAS functions ULIE calls, with the C signatures of the vendor v2 headers. Every one
// returns the vendor status (0 = success for both cuBLAS and hipBLAS).
struct BlasApi {
    BlasApi() = default;
    ~BlasApi();
    BlasApi(const BlasApi&) = delete;
    BlasApi& operator=(const BlasApi&) = delete;
    BlasApi(BlasApi&&) = delete;
    BlasApi& operator=(BlasApi&&) = delete;

    std::string name;  // "cublas" or "hipblas": the impl name in the ops registry
    std::string path;  // the file that was opened
    int (*create)(BlasHandle* handle) = nullptr;
    int (*destroy)(BlasHandle handle) = nullptr;
    int (*set_stream)(BlasHandle handle, void* stream) = nullptr;
    int (*sgemm)(BlasHandle handle, int trans_a, int trans_b, int m, int n, int k,
                 const float* alpha, const float* a, int lda, const float* b, int ldb,
                 const float* beta, float* c, int ldc) = nullptr;
    int op_n = 0;  // the vendor value of "no transpose"
    int op_t = 0;  // the vendor value of "transpose"
    void* library = nullptr;
};

// The library file names tried, in order: each in <exe dir>/lib/ first, then by plain name
// (the system search path). CUDA: libcublas.so.<runtime major>, libcublas.so (Windows:
// cublas64_<major>.dll); HIP: libhipblas.so.3, libhipblas.so.
std::vector<std::string> default_blas_candidates();

// Opens the first candidate that loads and has every function. nullptr when none does; `note`
// then says what was tried and the last error, in one line. On success `note` is "loaded <path>".
std::unique_ptr<BlasApi> load_blas(std::span<const std::string> candidates, std::string& note);

// The process-wide table, loaded once on first call (thread-safe); nullptr when not found.
const BlasApi* blas_api();

// What blas_api() did: "loaded <path>" or why nothing was loaded.
std::string_view blas_note();

}  // namespace ulie::gpu
