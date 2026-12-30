// SPDX-License-Identifier: Apache-2.0
// q4_weights.cuh: the packed INT4 weights of ops/gemm_q4_args.h as a kernel argument, and the
// checks and launch steps that the INT4 kernels share (T47, T48). One source for CUDA and HIP.
#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "gpu_device.h"
#include "gpu_errors.h"
#include "kernels/half_bits.cuh"
#include "ops/device.h"
#include "ops/gemm_q4_args.h"
#include "ulie/dtype.h"
#include "ulie/status.h"
#include "vendor.h"

namespace ulie::gpu {

// ops::Q4Weights as a kernel argument.
struct Q4View {
    const uint8_t* codes;
    const uint16_t* scales;
    const uint8_t* zeros;  // null: every zero point is 8
    size_t row_bytes;
    size_t groups;
    int n;
    int k;
    int group_shift;  // column >> group_shift is its group
    bool bf16;
};

// The scale and the zero point of one group.
struct Q4Group {
    float scale;
    uint32_t zero;
};

__device__ __forceinline__ Q4Group read_group(const Q4View& w, size_t row, int col) {
    const size_t g = row * w.groups + static_cast<size_t>(col >> w.group_shift);
    const uint16_t bits = w.scales[g];
    return {.scale = w.bf16 ? bf16_bits_to_f32_dev(bits) : f16_finite_to_f32_dev(bits),
            .zero = w.zeros != nullptr ? w.zeros[g] : static_cast<uint32_t>(ops::kQ4SymmetricZero)};
}

inline Q4View view_of(const ops::Q4Weights& w) {
    int shift = 31;  // one group: every column is in group 0
    if (w.group < w.k) {
        shift = w.group == 32 ? 5 : w.group == 64 ? 6 : 7;
    }
    return {.codes = w.codes,
            .scales = w.scales,
            .zeros = w.zeros,
            .row_bytes = w.stride / 2,
            .groups = w.groups(),
            .n = static_cast<int>(w.n),
            .k = static_cast<int>(w.k),
            .group_shift = shift,
            .bf16 = w.scale_type == DType::kBF16};
}

inline Status refuse(const ops::Device& device, const char* op, std::string_view why) {
    return Status::invalid_argument(device.id() + ": " + op + ": " + std::string(why));
}

inline Status check_weights(const ops::Device& device, const char* op, const ops::Q4Weights& w) {
    if (const std::string_view why = ops::q4_problem(w); !why.empty()) {
        return refuse(device, op, why);
    }
    if (w.n > static_cast<size_t>(INT_MAX) || w.stride > static_cast<size_t>(INT_MAX)) {
        return refuse(device, op, "size over INT_MAX");
    }
    return {};
}

inline Status check_gemm(const ops::Device& device, const char* op, const ops::GemmQ4Args& g) {
    if (g.a == nullptr || g.c == nullptr || g.lda < g.w.k || g.ldc < g.w.n) {
        return refuse(device, op, "null buffer or leading dimension too small");
    }
    return check_weights(device, op, g.w);
}

// Makes `device` the current one of this thread.
inline Status make_current(const ops::Device& device, const char* op) {
    const int ordinal = device_ordinal(device);
    if (ordinal < 0) {
        return refuse(device, op, "needs a GPU device");
    }
    return to_status(static_cast<cudaError_t>(use_device(ordinal)),
                     device.id() + ": cudaSetDevice");
}

}  // namespace ulie::gpu
