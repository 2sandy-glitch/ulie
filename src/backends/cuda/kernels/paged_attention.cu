// SPDX-License-Identifier: Apache-2.0
// paged_attention.cu: the paged KV write, paged decode attention (T23) and simple paged prefill
// attention (T24) on the GPU, FP32, one source for CUDA and HIP (D31). The KV layout is the CPU
// one (D30, backends/cpu/attention/paged_kv.h): per layer
// [num_blocks][block_size][kv_heads][head_dim], token slot s = block * block_size + offset. Checked
// against the CPU oracle with shuffled page tables by
// tests/unit/backend_gpu/gpu_paged_attention_test.cpp. Warp-level work goes through gpu_compat.h.

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <string>

#include "gpu_compat.h"
#include "gpu_device.h"
#include "gpu_errors.h"
#include "gpu_ops.h"
#include "kernels/kv_int8.cuh"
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
    return to_status(static_cast<cudaError_t>(use_device(ordinal)),
                     device.id() + ": cudaSetDevice");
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

// First key position a query at `pos` sees under a sliding window (0: no window): the rule of
// cpu::first_visible_key.
__device__ size_t first_key_of(size_t pos, size_t window) {
    return window == 0 || pos + 1 <= window ? 0 : pos + 1 - window;
}

// True when token t's page-table row, position and every block it reads are valid: the same
// checks as the CPU check_paged_args, done on the device because the tables live there. Blocks
// before a sliding window are not read, so they may be freed (-1).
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
    const size_t first_block = first_key_of(static_cast<size_t>(pos), a.window) / kv.block_size;
    for (size_t i = first_block; i < needed; ++i) {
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
//
// Split-KV (ST7, D48): with `partial` set, block (x, y) handles only the visible keys
// [y * split_len, (y + 1) * split_len) of its token, counted from its first visible key (0 without
// a sliding window), and writes the unnormalized partial result instead of the
// output: [m, l, acc[0 .. head_dim)] at partial + ((t * n_heads + h) * gridDim.y + y) * (d + 2),
// with m the block's running max, l = sum exp(s - m) and acc = sum exp(s - m) v. A split with no
// keys writes m = -inf, l = 0. paged_attention_merge_kernel combines the splits. With
// `split_len_at` set, split_len is read from there (a graph freezes by-value arguments, ST1).
template <bool kInt8>
__global__ void paged_attention_kernel(PagedAttentionArgs a, PagedKvView kv, unsigned* bad_tokens,
                                       size_t split_len, const uint32_t* split_len_at,
                                       float* partial) {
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

    const size_t split = blockIdx.y;
    if (split_len_at != nullptr) {
        split_len = *split_len_at;
    }
    float* slot = partial == nullptr
                      ? nullptr
                      : partial + ((t * a.n_heads + h) * gridDim.y + split) * (a.head_dim + 2);
    if (threadIdx.x == 0) {
        ok_s = token_ok(a, kv, t) ? 1 : 0;
        if (ok_s == 0 && h == 0 && split == 0 && bad_tokens != nullptr) {
            atomicAdd(bad_tokens, 1U);
        }
    }
    const float* q = a.q + (t * a.n_heads + h) * d;
    for (size_t i = threadIdx.x; i < d; i += blockDim.x) {
        q_s[i] = q[i];
    }
    __syncthreads();
    if (ok_s == 0) {
        if (slot != nullptr) {  // an empty partial: the merge gives a zero output
            for (size_t i = threadIdx.x; i < d + 2; i += blockDim.x) {
                slot[i] = i == 0 ? -INFINITY : 0.0F;
            }
            return;
        }
        for (size_t i = threadIdx.x; i < d; i += blockDim.x) {
            out[i] = 0.0F;
        }
        return;
    }

    const size_t row = kv.kv_heads * d;
    const size_t kv_off = (h / (a.n_heads / a.n_kv_heads)) * d;
    const int32_t* blocks = a.indices + a.indptr[a.token_seq[t]];
    const size_t all_keys = static_cast<size_t>(a.positions[t]) + 1;
    const size_t window_start = first_key_of(all_keys - 1, a.window);
    const size_t first_key = slot == nullptr ? window_start : window_start + split * split_len;
    const size_t split_end = first_key + split_len;
    const size_t visible = (slot == nullptr || all_keys < split_end) ? all_keys : split_end;

    float m = -INFINITY;
    float l = 0.0F;
    float acc[kPerLane];
#pragma unroll
    for (int c = 0; c < kPerLane; ++c) {
        acc[c] = 0.0F;
    }
    for (size_t j = first_key + static_cast<size_t>(warp); j < visible;
         j += static_cast<size_t>(warps)) {
        const auto b = static_cast<size_t>(blocks[j / kv.block_size]);
        const size_t base = (b * kv.block_size + j % kv.block_size) * row + kv_off;
        const KvRow<kInt8> kv_row(kv, base, b * kv.block_size + j % kv.block_size,
                                  h / (a.n_heads / a.n_kv_heads));
        float part = 0.0F;
        for (size_t i = static_cast<size_t>(lane); i < d; i += ULIE_WARP) {
            part += q_s[i] * kv_row.key(i);
        }
        const float s = a.scale * warp_sum(part);
        const float m_new = fmaxf(m, s);
        const float corr = expf(m - m_new);  // 0 on the first key (m = -inf)
        const float p = expf(s - m_new);
        const float pv = kv_row.value_weight(p);
        l = l * corr + p;
#pragma unroll
        for (int c = 0; c < kPerLane; ++c) {
            const size_t i = static_cast<size_t>(lane) + static_cast<size_t>(c) * ULIE_WARP;
            if (i < d) {
                acc[c] = acc[c] * corr + pv * kv_row.value(i);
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
        if (l_s[w] > 0.0F) {  // a warp with no keys has l = 0 and m = -inf
            total += l_s[w] * expf(m_s[w] - big);
        }
    }
    if (slot != nullptr && total == 0.0F) {  // this split has no keys for this token
        for (size_t i = threadIdx.x; i < d + 2; i += blockDim.x) {
            slot[i] = i == 0 ? -INFINITY : 0.0F;
        }
        return;
    }
    const float inv_total = 1.0F / total;
    for (size_t i = threadIdx.x; i < d; i += blockDim.x) {
        float sum = 0.0F;
        for (int w = 0; w < warps; ++w) {
            if (l_s[w] > 0.0F) {
                sum += acc_s[w][i] * expf(m_s[w] - big);
            }
        }
        if (slot != nullptr) {
            slot[2 + i] = sum;
        } else {
            out[i] = sum * inv_total;
        }
    }
    if (slot != nullptr && threadIdx.x == 0) {
        slot[0] = big;
        slot[1] = total;
    }
}

// Launches the decode kernel for the storage `kv` uses.
void launch_attention(dim3 grid, const PagedAttentionArgs& a, const PagedKvView& kv,
                      unsigned* bad_tokens, size_t split_len, const uint32_t* split_len_at,
                      float* partial, cudaStream_t stream) {
    if (kv.v8 != nullptr) {
        paged_attention_kernel<true>
            <<<grid, kBlock, 0, stream>>>(a, kv, bad_tokens, split_len, split_len_at, partial);
    } else {
        paged_attention_kernel<false>
            <<<grid, kBlock, 0, stream>>>(a, kv, bad_tokens, split_len, split_len_at, partial);
    }
}

// One block per (token, head): merges the splits' partial results exactly, as the warps are
// merged above: M = max_s m_s, out = sum_s acc_s exp(m_s - M) / sum_s l_s exp(m_s - M). All splits
// empty (a bad token): a zero output.
__global__ void paged_attention_merge_kernel(size_t n_heads, size_t head_dim, size_t splits,
                                             const float* partial, float* out_all) {
    const size_t th = blockIdx.x;  // t * n_heads + h
    const float* part = partial + th * splits * (head_dim + 2);
    float* out = out_all + th * head_dim;
    float big = -INFINITY;
    for (size_t s = 0; s < splits; ++s) {
        big = fmaxf(big, part[s * (head_dim + 2)]);
    }
    float total = 0.0F;
    for (size_t s = 0; s < splits; ++s) {
        const float l = part[s * (head_dim + 2) + 1];
        if (l > 0.0F) {
            total += l * expf(part[s * (head_dim + 2)] - big);
        }
    }
    const float inv_total = total > 0.0F ? 1.0F / total : 0.0F;
    for (size_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float sum = 0.0F;
        for (size_t s = 0; s < splits; ++s) {
            const float* ps = part + s * (head_dim + 2);
            if (ps[1] > 0.0F) {
                sum += ps[2 + i] * expf(ps[0] - big);
            }
        }
        out[i] = sum * inv_total;
    }
    static_cast<void>(n_heads);
}

constexpr int kPrefillBlock = 512;  // 16 warps of 32 or 8 of 64: at least kPrefillTile warps
constexpr int kKeyChunk = 16;       // keys staged in shared memory at a time

// Prefill: one block per (tile, query head). The tile's tokens (at most kPrefillTile, one
// sequence) share every key read: the block stages kKeyChunk keys and values of the KV head in
// shared memory, and warp w runs the online softmax of token w over them, skipping keys past its
// position and before its sliding window. One warp per token walks the keys in order, so each
// token's sums run in key order.
// A token that is invalid, or not of the tile's sequence, gets zeros and is counted (head 0).
template <bool kInt8>
__global__ void paged_prefill_kernel(PagedAttentionArgs a, PagedKvView kv, const PrefillTile* tiles,
                                     unsigned* bad_tokens) {
    __shared__ float q_s[kPrefillTile][kMaxPagedHeadDim];
    __shared__ float k_s[kKeyChunk][kMaxPagedHeadDim];
    __shared__ float v_s[kKeyChunk][kMaxPagedHeadDim];
    __shared__ int ok_s[kPrefillTile];
    __shared__ int visible_s;
    __shared__ int start_s;  // the first key any token of the tile sees

    const PrefillTile tile = tiles[blockIdx.x / a.n_heads];
    const size_t h = blockIdx.x % a.n_heads;
    const size_t d = a.head_dim;
    const int lane = lane_id();
    const int warp = static_cast<int>(threadIdx.x / ULIE_WARP);
    const int n = tile.n_tokens < kPrefillTile ? tile.n_tokens : kPrefillTile;
    if (tile.first_token < 0 || n <= 0 ||
        static_cast<size_t>(tile.first_token) + static_cast<size_t>(n) > a.n_tokens) {
        return;  // a malformed tile writes nothing (the same for every thread of the block)
    }
    const auto first = static_cast<size_t>(tile.first_token);

    if (threadIdx.x == 0) {
        int visible = 0;
        int start = INT_MAX;
        const int32_t seq = a.token_seq[first];
        for (int w = 0; w < n; ++w) {
            const size_t t = first + static_cast<size_t>(w);
            const bool ok = a.token_seq[t] == seq && token_ok(a, kv, t);
            ok_s[w] = ok ? 1 : 0;
            if (ok) {
                const int32_t p = a.positions[t];
                const int own = static_cast<int>(first_key_of(static_cast<size_t>(p), a.window));
                visible = p + 1 > visible ? p + 1 : visible;
                start = own < start ? own : start;
            }
            if (!ok && h == 0 && bad_tokens != nullptr) {
                atomicAdd(bad_tokens, 1U);
            }
        }
        visible_s = visible;
        start_s = start;
    }
    for (size_t x = threadIdx.x; x < static_cast<size_t>(n) * d; x += blockDim.x) {
        const size_t w = x / d;
        q_s[w][x % d] = a.q[((first + w) * a.n_heads + h) * d + x % d];
    }
    __syncthreads();

    const size_t row = kv.kv_heads * d;
    const size_t kv_off = (h / (a.n_heads / a.n_kv_heads)) * d;
    const bool mine = warp < n && ok_s[warp] != 0;
    const int32_t pos = mine ? a.positions[first + static_cast<size_t>(warp)] : -1;
    const int32_t lo =
        mine ? static_cast<int32_t>(first_key_of(static_cast<size_t>(pos), a.window)) : 0;
    const int32_t* blocks = visible_s > 0 ? a.indices + a.indptr[a.token_seq[first]] : nullptr;

    float m = -INFINITY;
    float l = 0.0F;
    float acc[kPerLane];
#pragma unroll
    for (int c = 0; c < kPerLane; ++c) {
        acc[c] = 0.0F;
    }
    for (int c0 = start_s; c0 < visible_s; c0 += kKeyChunk) {
        const int chunk_n = visible_s - c0 < kKeyChunk ? visible_s - c0 : kKeyChunk;
        for (size_t x = threadIdx.x; x < static_cast<size_t>(chunk_n) * d; x += blockDim.x) {
            const size_t jj = x / d;
            const size_t j = static_cast<size_t>(c0) + jj;
            const int32_t id = blocks[j / kv.block_size];
            if (id < 0 || static_cast<size_t>(id) >= kv.num_blocks) {
                continue;  // a freed block between two tokens' windows: no token reads this key
            }
            const auto b = static_cast<size_t>(id);
            const size_t base = (b * kv.block_size + j % kv.block_size) * row + kv_off;
            const KvRow<kInt8> kv_row(kv, base, b * kv.block_size + j % kv.block_size,
                                      h / (a.n_heads / a.n_kv_heads));
            k_s[jj][x % d] = kv_row.key(x % d);
            v_s[jj][x % d] = kv_row.value_weight(kv_row.value(x % d));
        }
        __syncthreads();
        if (mine) {
            for (int jj = lo > c0 ? lo - c0 : 0; jj < chunk_n && c0 + jj <= pos; ++jj) {
                float part = 0.0F;
                for (size_t i = static_cast<size_t>(lane); i < d; i += ULIE_WARP) {
                    part += q_s[warp][i] * k_s[jj][i];
                }
                const float sc = a.scale * warp_sum(part);
                const float m_new = fmaxf(m, sc);
                const float corr = expf(m - m_new);
                const float p = expf(sc - m_new);
                l = l * corr + p;
#pragma unroll
                for (int c = 0; c < kPerLane; ++c) {
                    const size_t i = static_cast<size_t>(lane) + static_cast<size_t>(c) * ULIE_WARP;
                    if (i < d) {
                        acc[c] = acc[c] * corr + p * v_s[jj][i];
                    }
                }
                m = m_new;
            }
        }
        __syncthreads();
    }
    if (warp < n) {
        float* out = a.out + ((first + static_cast<size_t>(warp)) * a.n_heads + h) * d;
        const float inv = mine ? 1.0F / l : 0.0F;
#pragma unroll
        for (int c = 0; c < kPerLane; ++c) {
            const size_t i = static_cast<size_t>(lane) + static_cast<size_t>(c) * ULIE_WARP;
            if (i < d) {
                out[i] = mine ? acc[c] * inv : 0.0F;
            }
        }
    }
}

// The int8 form of paged_kv_write_kernel (ST2): keys become FP16, each (token, KV head) row of
// values is quantised as cpu::quantize_kv_row does. The block's threads share a row's maximum, then
// each writes its own numbers.
__global__ void paged_kv_write_int8_kernel(PagedKvView kv, const int64_t* slots, const float* k,
                                           const float* v, unsigned* bad_slots) {
    __shared__ float scratch[ULIE_MAX_WARP];
    const size_t t = blockIdx.x;
    const size_t d = kv.head_dim;
    const int64_t slot = slots[t];
    const auto total = static_cast<int64_t>(kv.num_blocks * kv.block_size);
    if (slot < 0 || slot >= total) {
        if (threadIdx.x == 0 && bad_slots != nullptr) {
            atomicAdd(bad_slots, 1U);
        }
        return;
    }
    for (size_t head = 0; head < kv.kv_heads; ++head) {
        const size_t from = (t * kv.kv_heads + head) * d;
        const size_t to = static_cast<size_t>(slot) * kv.kv_heads + head;
        float big = 0.0F;
        for (size_t i = threadIdx.x; i < d; i += blockDim.x) {
            kv.k16[to * d + i] = f32_to_f16_bits_dev(k[from + i]);
            big = fmaxf(big, kv_magnitude(v[from + i]));
        }
        const float scale = block_reduce<true>(big, scratch) / 127.0F;
        if (threadIdx.x == 0) {
            kv.v_scale[to] = scale;
        }
        for (size_t i = threadIdx.x; i < d; i += blockDim.x) {
            kv.v8[to * d + i] = kv_quantize(v[from + i], scale);
        }
    }
}

}  // namespace

Status paged_kv_write(ops::Device& device, const PagedKvView& kv, const int64_t* slots, size_t n,
                      const float* k, const float* v, unsigned* bad_slots, ops::Stream& stream) {
    if (n == 0) {
        return {};
    }
    if (!kv.has_storage() || slots == nullptr || k == nullptr || v == nullptr) {
        return Status::invalid_argument(device.id() + ": paged_kv_write: null buffer");
    }
    if (kv.kv_heads == 0 || kv.head_dim == 0 || kv.block_size == 0 || kv.num_blocks == 0) {
        return Status::invalid_argument(device.id() + ": paged_kv_write: zero size");
    }
    ULIE_RETURN_IF_ERROR(begin(device, "paged_kv_write"));
    if (kv.v8 != nullptr) {
        paged_kv_write_int8_kernel<<<static_cast<unsigned>(n), kBlock, 0, native(stream)>>>(
            kv, slots, k, v, bad_slots);
    } else {
        paged_kv_write_kernel<<<static_cast<unsigned>(n), kBlock, 0, native(stream)>>>(
            kv, slots, k, v, bad_slots);
    }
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
        a.indptr == nullptr || a.indices == nullptr || !kv.has_storage()) {
        return Status::invalid_argument(device.id() + ": paged_attention: null buffer");
    }
    const size_t blocks = a.n_tokens * a.n_heads;
    if (blocks > 0x7FFFFFFFU) {
        return Status::invalid_argument(device.id() + ": paged_attention: too many token heads");
    }
    ULIE_RETURN_IF_ERROR(begin(device, "paged_attention"));
    launch_attention(dim3(static_cast<unsigned>(blocks)), a, kv, bad_tokens, 0, nullptr, nullptr,
                     native(stream));
    return to_status(cudaGetLastError(), device.id() + ": paged_attention launch");
}

size_t split_kv_count(const SplitKvWork& work, size_t max_visible) {
    if (work.chunk == 0 || work.max_splits <= 1 || max_visible <= work.chunk) {
        return 1;
    }
    return std::min(work.max_splits, (max_visible + work.chunk - 1) / work.chunk);
}

size_t split_kv_len(const SplitKvWork& work, size_t max_visible) {
    const size_t splits = split_kv_count(work, max_visible);
    return (max_visible + splits - 1) / splits;
}

Status paged_attention_split(ops::Device& device, const PagedAttentionArgs& a,
                             const PagedKvView& kv, const SplitKvWork& work, size_t max_visible,
                             unsigned* bad_tokens, ops::Stream& stream) {
    const size_t splits = split_kv_count(work, max_visible);
    if (splits == 1) {
        return paged_attention(device, a, kv, bad_tokens, stream);
    }
    if (work.partial == nullptr) {
        return Status::invalid_argument(device.id() + ": paged_attention_split: no workspace");
    }
    if (a.n_tokens * a.n_heads * splits * (a.head_dim + 2) > work.capacity) {
        return Status::invalid_argument(device.id() +
                                        ": paged_attention_split: workspace too small");
    }
    if (splits > 65535U) {
        return Status::invalid_argument(device.id() + ": paged_attention_split: too many splits");
    }
    // The same checks as paged_attention, then the split grid and the merge.
    if (a.n_tokens == 0) {
        return {};
    }
    if (a.n_heads == 0 || a.n_kv_heads == 0 || a.head_dim == 0 || a.n_heads % a.n_kv_heads != 0 ||
        a.head_dim > kMaxPagedHeadDim || kv.kv_heads != a.n_kv_heads || kv.head_dim != a.head_dim ||
        kv.block_size == 0) {
        return Status::invalid_argument(device.id() + ": paged_attention_split: bad shape");
    }
    if (a.q == nullptr || a.out == nullptr || a.positions == nullptr || a.token_seq == nullptr ||
        a.indptr == nullptr || a.indices == nullptr || !kv.has_storage()) {
        return Status::invalid_argument(device.id() + ": paged_attention_split: null buffer");
    }
    const size_t blocks = a.n_tokens * a.n_heads;
    if (blocks > 0x7FFFFFFFU) {
        return Status::invalid_argument(device.id() + ": paged_attention_split: too many heads");
    }
    ULIE_RETURN_IF_ERROR(begin(device, "paged_attention_split"));
    const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(splits));
    launch_attention(grid, a, kv, bad_tokens, split_kv_len(work, max_visible), work.split_len,
                     work.partial, native(stream));
    ULIE_RETURN_IF_ERROR(
        to_status(cudaGetLastError(), device.id() + ": paged_attention_split launch"));
    paged_attention_merge_kernel<<<static_cast<unsigned>(blocks), kBlock, 0, native(stream)>>>(
        a.n_heads, a.head_dim, splits, work.partial, a.out);
    return to_status(cudaGetLastError(), device.id() + ": paged_attention_split merge launch");
}

Status paged_prefill_attention(ops::Device& device, const PagedAttentionArgs& a,
                               const PagedKvView& kv, const PrefillTile* tiles, size_t n_tiles,
                               unsigned* bad_tokens, ops::Stream& stream) {
    if (n_tiles == 0 || a.n_tokens == 0) {
        return {};
    }
    if (a.n_heads == 0 || a.n_kv_heads == 0 || a.head_dim == 0 || a.n_heads % a.n_kv_heads != 0) {
        return Status::invalid_argument(
            device.id() +
            ": paged_prefill_attention: heads must be > 0 and a multiple of kv heads");
    }
    if (a.head_dim > kMaxPagedHeadDim) {
        return Status::invalid_argument(device.id() + ": paged_prefill_attention: head_dim " +
                                        std::to_string(a.head_dim) + " over " +
                                        std::to_string(kMaxPagedHeadDim));
    }
    if (kv.kv_heads != a.n_kv_heads || kv.head_dim != a.head_dim || kv.block_size == 0) {
        return Status::invalid_argument(device.id() +
                                        ": paged_prefill_attention: KV layer shape does not match");
    }
    if (a.q == nullptr || a.out == nullptr || a.positions == nullptr || a.token_seq == nullptr ||
        a.indptr == nullptr || a.indices == nullptr || !kv.has_storage() || tiles == nullptr) {
        return Status::invalid_argument(device.id() + ": paged_prefill_attention: null buffer");
    }
    const size_t blocks = n_tiles * a.n_heads;
    if (blocks > 0x7FFFFFFFU) {
        return Status::invalid_argument(device.id() + ": paged_prefill_attention: too many tiles");
    }
    ULIE_RETURN_IF_ERROR(begin(device, "paged_prefill_attention"));
    if (kv.v8 != nullptr) {
        paged_prefill_kernel<true>
            <<<static_cast<unsigned>(blocks), kPrefillBlock, 0, native(stream)>>>(a, kv, tiles,
                                                                                  bad_tokens);
    } else {
        paged_prefill_kernel<false>
            <<<static_cast<unsigned>(blocks), kPrefillBlock, 0, native(stream)>>>(a, kv, tiles,
                                                                                  bad_tokens);
    }
    return to_status(cudaGetLastError(), device.id() + ": paged_prefill_attention launch");
}

}  // namespace ulie::gpu
