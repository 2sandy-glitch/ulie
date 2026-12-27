// SPDX-License-Identifier: Apache-2.0
// kv_int8.cuh: how the attention kernels read one key/value row, from FP32 or int8 KV (ST2). The
// int8 format and its rules are those of the CPU twin, cpu::quantize_kv_row
// (backends/cpu/attention/paged_kv_int8.h).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "gpu_ops.h"
#include "kernels/half_bits.cuh"
#include "vendor.h"

namespace ulie::gpu {

// |x|, with infinity for a NaN, so a bad number always reaches the row's maximum.
__device__ __forceinline__ float kv_magnitude(float x) {
    return isnan(x) ? INFINITY : fabsf(x);
}

// x in steps of `scale`, halves to even; 0 when the row has no usable scale.
__device__ __forceinline__ int8_t kv_quantize(float x, float scale) {
    if (!(scale > 0.0F) || isinf(scale)) {
        return 0;
    }
    return static_cast<int8_t>(fminf(fmaxf(rintf(x / scale), -127.0F), 127.0F));
}

// The keys and values of one KV head at one token slot. `base` is the row's first element,
// (slot * kv_heads + head) * head_dim; slot and head find its scale without a division. A
// value's softmax weight takes the row's scale once, not once per element.
template <bool kInt8>
struct KvRow;

template <>
struct KvRow<false> {
    const float* k;
    const float* v;

    __device__ KvRow(const PagedKvView& kv, size_t base, size_t /*slot*/, size_t /*head*/)
        : k(kv.k + base), v(kv.v + base) {}

    __device__ float key(size_t i) const { return k[i]; }

    __device__ float value(size_t i) const { return v[i]; }

    __device__ float value_weight(float p) const { return p; }
};

template <>
struct KvRow<true> {
    const uint16_t* k;
    const int8_t* v;
    float v_scale;

    __device__ KvRow(const PagedKvView& kv, size_t base, size_t slot, size_t head)
        : k(kv.k16 + base), v(kv.v8 + base), v_scale(kv.v_scale[slot * kv.kv_heads + head]) {}

    __device__ float key(size_t i) const { return f16_bits_to_f32_dev(k[i]); }

    __device__ float value(size_t i) const { return static_cast<float>(v[i]); }

    __device__ float value_weight(float p) const { return p * v_scale; }
};

}  // namespace ulie::gpu
