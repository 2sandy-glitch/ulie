// SPDX-License-Identifier: Apache-2.0
// paged_attention.cu: the paged KV write and paged decode attention on the GPU (T23), FP32, one
// source for CUDA and HIP (D31). The KV layout is the CPU one (D30, backends/cpu/paged_kv.h):
// per layer [num_blocks][block_size][kv_heads][head_dim], token slot s = block * block_size +
// offset. Checked against the CPU oracle with shuffled page tables by
// tests/unit/backend_gpu/gpu_paged_attention_test.cpp. Warp-level work goes through gpu_compat.h.

#include <cstddef>
#include <cstdint>
#include <string>

#include "gpu_compat.h"
#include "gpu_device.h"
#include "gpu_errors.h"
#include "gpu_ops.h"
#include "ops/device.h"
#include "ulie/status.h"
#include "vendor.h"

namespace ulie::gpu {

namespace {

constexpr int kBlock = 128;  // a multiple of every warp size (32, 64)
constexpr int kMaxWarps = kBlock / 32;
constexpr int kPerLane = static_cast<int>(kMaxPagedHeadDim) / 32;  // head_dim floats per lane

cudaStream_t native(ops::Stream& stream) {
    return static_cast<cudaStream_t>(stream.native_handle());
}

Status begin(const ops::Device& device, const char* op) {
    const int ordinal = device_ordinal(device);
    if (ordinal < 0) {
        return Status::invalid_argument(device.id() + ": " + op + " needs a GPU device");
    }
    return to_status(cudaSetDevice(ordinal), device.id() + ": cudaSetDevice");
}

// One block per token: copies row t of k and v into slot slots[t]. A slot outside the layer is
// skipped and counted in *bad_slots (when not null).
__global__ void paged_kv_write_kernel(PagedKvView kv, const int64_t* slots, const float* k,
                                      const float* v, unsigned* bad_slots) {
    const size_t t = blockIdx.x;
    const size_t row = kv.kv_heads * kv.head_dim;
    const int64_t slot = slots[t];
    const auto total = static_cast<int64_t>(kv.num_blocks * kv.block_size);
    if (slot < 0 || slot >= total) {
        if (threadIdx.x == 0 && bad_slots != nullptr) {
            atomicAdd(bad_slots, 1U);
        }
        return;
    }
    const size_t dst = static_cast<size_t>(slot) * row;
    for (size_t i = threadIdx.x; i < row; i += blockDim.x) {
        kv.k[dst + i] = k[t * row + i];
        kv.v[dst + i] = v[t * row + i];
    }
}

// True when token t's page-table row, position and every block it reads are valid: the same
// checks as the CPU check_paged_args, done on the device because the tables live there.
__device__ bool token_ok(const PagedAttentionArgs& a, const PagedKvView& kv, size_t t) {
    const int32_t s = a.token_seq[t];
    if (s < 0 || static_cast<size_t>(s) >= a.n_seqs) {
        return false;
    }
    const int32_t first = a.indptr[s];
    const int32_t last = a.indptr[s + 1];
    const int32_t pos = a.positions[t];
    if (first < 0 || last < first || pos < 0) {
        return false;
    }
    const size_t needed = static_cast<size_t>(pos) / kv.block_size + 1;
    if (needed > static_cast<size_t>(last - first)) {
        return false;
    }
    for (size_t i = 0; i < needed; ++i) {
        const int32_t b = a.indices[static_cast<size_t>(first) + i];
        if (b < 0 || static_cast<size_t>(b) >= kv.num_blocks) {
            return false;
        }
    }
    return true;
}

// One block per (token, query head). Each warp walks keys j = warp, warp + warps, ... with an
// online softmax (running max m, running sum l, output accumulator acc spread over the lanes,
// kPerLane floats each); the warps' partial results are then merged through shared memory:
//   M = max_w m_w,  out = sum_w acc_w * exp(m_w - M) / sum_w l_w * exp(m_w - M).
// A bad token (token_ok false) gets a zero output and adds 1 to *bad_tokens once.
__global__ void paged_attention_kernel(PagedAttentionArgs a, PagedKvView kv, unsigned* bad_tokens) {
    __shared__ float q_s[kMaxPagedHeadDim];
    __shared__ float acc_s[kMaxWarps][kMaxPagedHeadDim];
    __shared__ float m_s[kMaxWarps];
    __shared__ float l_s[kMaxWarps];
    __shared__ int ok_s;

    const size_t t = blockIdx.x / a.n_heads;
    const size_t h = blockIdx.x % a.n_heads;
    const size_t d = a.head_dim;
    const int lane = lane_id();
    const int warp = static_cast<int>(threadIdx.x / ULIE_WARP);
    const int warps = static_cast<int>(blockDim.x / ULIE_WARP);
    float* out = a.out + (t * a.n_heads + h) * d;

    if (threadIdx.x == 0) {
        ok_s = token_ok(a, kv, t) ? 1 : 0;
        if (ok_s == 0 && h == 0 && bad_tokens != nullptr) {
            atomicAdd(bad_tokens, 1U);
        }
    }
    const float* q = a.q + (t * a.n_heads + h) * d;
    for (size_t i = threadIdx.x; i < d; i += blockDim.x) {
        q_s[i] = q[i];
    }
    __syncthreads();
    if (ok_s == 0) {
        for (size_t i = threadIdx.x; i < d; i += blockDim.x) {
            out[i] = 0.0F;
        }
        return;
    }

    const size_t row = kv.kv_heads * d;
    const size_t kv_off = (h / (a.n_heads / a.n_kv_heads)) * d;
    const int32_t* blocks = a.indices + a.indptr[a.token_seq[t]];
    const size_t visible = static_cast<size_t>(a.positions[t]) + 1;

    float m = -INFINITY;
    float l = 0.0F;
    float acc[kPerLane];
#pragma unroll
    for (int c = 0; c < kPerLane; ++c) {
        acc[c] = 0.0F;
    }
    for (size_t j = static_cast<size_t>(warp); j < visible; j += static_cast<size_t>(warps)) {
        const auto b = static_cast<size_t>(blocks[j / kv.block_size]);
        const size_t base = (b * kv.block_size + j % kv.block_size) * row + kv_off;
        const float* kr = kv.k + base;
        const float* vr = kv.v + base;
        float part = 0.0F;
        for (size_t i = static_cast<size_t>(lane); i < d; i += ULIE_WARP) {
            part += q_s[i] * kr[i];
        }
        const float s = a.scale * warp_sum(part);
        const float m_new = fmaxf(m, s);
        const float corr = expf(m - m_new);  // 0 on the first key (m = -inf)
        const float p = expf(s - m_new);
        l = l * corr + p;
#pragma unroll
        for (int c = 0; c < kPerLane; ++c) {
            const size_t i = static_cast<size_t>(lane) + static_cast<size_t>(c) * ULIE_WARP;
            if (i < d) {
                acc[c] = acc[c] * corr + p * vr[i];
            }
        }
        m = m_new;
    }

#pragma unroll
    for (int c = 0; c < kPerLane; ++c) {
        const size_t i = static_cast<size_t>(lane) + static_cast<size_t>(c) * ULIE_WARP;
        if (i < d) {
            acc_s[warp][i] = acc[c];
        }
    }
    if (lane == 0) {
        m_s[warp] = m;
        l_s[warp] = l;
    }
    __syncthreads();

    float big = -INFINITY;
    for (int w = 0; w < warps; ++w) {
        big = fmaxf(big, m_s[w]);
    }
    float total = 0.0F;
    for (int w = 0; w < warps; ++w) {
        total += l_s[w] * expf(m_s[w] - big);  // a warp with no keys has l = 0 and m = -inf
    }
    const float inv_total = 1.0F / total;
    for (size_t i = threadIdx.x; i < d; i += blockDim.x) {
        float sum = 0.0F;
        for (int w = 0; w < warps; ++w) {
            if (l_s[w] > 0.0F) {
                sum += acc_s[w][i] * expf(m_s[w] - big);
            }
        }
        out[i] = sum * inv_total;
    }
}

}  // namespace

Status paged_kv_write(ops::Device& device, const PagedKvView& kv, const int64_t* slots, size_t n,
                      const float* k, const float* v, unsigned* bad_slots, ops::Stream& stream) {
    if (n == 0) {
        return {};
    }
    if (kv.k == nullptr || kv.v == nullptr || slots == nullptr || k == nullptr || v == nullptr) {
        return Status::invalid_argument(device.id() + ": paged_kv_write: null buffer");
    }
    if (kv.kv_heads == 0 || kv.head_dim == 0 || kv.block_size == 0 || kv.num_blocks == 0) {
        return Status::invalid_argument(device.id() + ": paged_kv_write: zero size");
    }
    ULIE_RETURN_IF_ERROR(begin(device, "paged_kv_write"));
    paged_kv_write_kernel<<<static_cast<unsigned>(n), kBlock, 0, native(stream)>>>(kv, slots, k, v,
                                                                                   bad_slots);
    return to_status(cudaGetLastError(), device.id() + ": paged_kv_write launch");
}

Status paged_attention(ops::Device& device, const PagedAttentionArgs& a, const PagedKvView& kv,
                       unsigned* bad_tokens, ops::Stream& stream) {
    if (a.n_tokens == 0) {
        return {};
    }
    if (a.n_heads == 0 || a.n_kv_heads == 0 || a.head_dim == 0 || a.n_heads % a.n_kv_heads != 0) {
        return Status::invalid_argument(
            device.id() + ": paged_attention: heads must be > 0 and a multiple of kv heads");
    }
    if (a.head_dim > kMaxPagedHeadDim) {
        return Status::invalid_argument(device.id() + ": paged_attention: head_dim " +
                                        std::to_string(a.head_dim) + " over " +
                                        std::to_string(kMaxPagedHeadDim));
    }
    if (kv.kv_heads != a.n_kv_heads || kv.head_dim != a.head_dim || kv.block_size == 0) {
        return Status::invalid_argument(device.id() +
                                        ": paged_attention: KV layer shape does not match");
    }
    if (a.q == nullptr || a.out == nullptr || a.positions == nullptr || a.token_seq == nullptr ||
        a.indptr == nullptr || a.indices == nullptr || kv.k == nullptr || kv.v == nullptr) {
        return Status::invalid_argument(device.id() + ": paged_attention: null buffer");
    }
    const size_t blocks = a.n_tokens * a.n_heads;
    if (blocks > 0x7FFFFFFFU) {
        return Status::invalid_argument(device.id() + ": paged_attention: too many token heads");
    }
    ULIE_RETURN_IF_ERROR(begin(device, "paged_attention"));
    paged_attention_kernel<<<static_cast<unsigned>(blocks), kBlock, 0, native(stream)>>>(
        a, kv, bad_tokens);
    return to_status(cudaGetLastError(), device.id() + ": paged_attention launch");
}

}  // namespace ulie::gpu
