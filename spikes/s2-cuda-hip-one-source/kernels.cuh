// kernels.cuh: one kernel source for CUDA and HIP.
// Rules this file follows (the point of spike S2):
//   - no inline PTX / GCN asm
//   - no hard-coded warp size: kernels are templated on W (32 or 64)
//   - shuffles only through ULIE_SHFL_XOR from vendor.h
//   - fp16 via __half / __half2float, which exist under both vendors
// Throwaway spike code: correct and simple, not fast.
#pragma once
#include "vendor.h"

template <int W>
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = W / 2; o > 0; o >>= 1) v += ULIE_SHFL_XOR(v, o, W);
  return v;
}

template <int W>
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = W / 2; o > 0; o >>= 1) v = fmaxf(v, ULIE_SHFL_XOR(v, o, W));
  return v;
}

// Block-wide reduce. sh must hold at least blockDim.x / W floats (<= W).
template <int W, bool IS_MAX>
__device__ float block_reduce(float v, float* sh) {
  const int lane = threadIdx.x % W;
  const int wid = threadIdx.x / W;
  const int nwarps = (blockDim.x + W - 1) / W;
  v = IS_MAX ? warp_max<W>(v) : warp_sum<W>(v);
  if (lane == 0) sh[wid] = v;
  __syncthreads();
  const float ident = IS_MAX ? -INFINITY : 0.0f;
  v = (threadIdx.x < nwarps) ? sh[threadIdx.x] : ident;
  if (wid == 0) v = IS_MAX ? warp_max<W>(v) : warp_sum<W>(v);
  if (threadIdx.x == 0) sh[0] = v;
  __syncthreads();
  const float r = sh[0];
  __syncthreads();
  return r;
}

// ---------------------------------------------------------------- RMSNorm
// y[r, i] = x[r, i] / sqrt(mean(x[r,:]^2) + eps) * w[i]. One block per row.
template <int W>
__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ y, int hidden, float eps) {
  __shared__ float sh[ULIE_MAX_WARP];
  const float* xr = x + (size_t)blockIdx.x * hidden;
  float* yr = y + (size_t)blockIdx.x * hidden;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) ss += xr[i] * xr[i];
  ss = block_reduce<W, false>(ss, sh);
  const float inv = rsqrtf(ss / (float)hidden + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}

// FP16 RMSNorm with FP32 accumulation (the T4 path: no bf16, risk RK-14).
// x, w, y are fp16; the sum of squares and the scale stay in fp32. With |x| ~ 300,
// x*x = 90000 > 65504 (fp16 max), so an fp16 accumulator would give inf. This one must not.
template <int W>
__global__ void rmsnorm_f16_kernel(const __half* __restrict__ x, const __half* __restrict__ w,
                                   __half* __restrict__ y, int hidden, float eps) {
  __shared__ float sh[ULIE_MAX_WARP];
  const __half* xr = x + (size_t)blockIdx.x * hidden;
  __half* yr = y + (size_t)blockIdx.x * hidden;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = __half2float(xr[i]);
    ss += v * v;
  }
  ss = block_reduce<W, false>(ss, sh);
  const float inv = rsqrtf(ss / (float)hidden + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x)
    yr[i] = __float2half(__half2float(xr[i]) * inv * __half2float(w[i]));
}

// ------------------------------------------------- Paged decode attention
// One query token per sequence (decode). KV cache is paged:
//   k_cache, v_cache: [num_blocks, block_size, num_kv_heads, head_dim] (fp16)
//   block_tables:     [num_seqs, max_blocks_per_seq] (physical block ids)
//   q, out:           [num_seqs, num_q_heads, head_dim] (fp32)
// GQA: q head h reads kv head h / (num_q_heads / num_kv_heads).
// Grid (num_q_heads, num_seqs). Dynamic shared memory: max_context floats for logits.
template <int W>
__global__ void paged_decode_attention_kernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ block_tables,
    const int* __restrict__ context_lens, float* __restrict__ out, int num_q_heads,
    int num_kv_heads, int head_dim, int block_size, int max_blocks_per_seq, float scale) {
  extern __shared__ float logits[];
  __shared__ float sh[ULIE_MAX_WARP];

  const int h = blockIdx.x;
  const int s = blockIdx.y;
  const int kvh = h / (num_q_heads / num_kv_heads);
  const int ctx = context_lens[s];
  const float* qv = q + ((size_t)s * num_q_heads + h) * head_dim;
  const int* table = block_tables + (size_t)s * max_blocks_per_seq;

  const int lane = threadIdx.x % W;
  const int wid = threadIdx.x / W;
  const int nwarps = blockDim.x / W;

  // 1) logits: one warp per token, lanes split head_dim.
  for (int t = wid; t < ctx; t += nwarps) {
    const int phys = table[t / block_size];
    const int off = t % block_size;
    const __half* kv = k_cache + (((size_t)phys * block_size + off) * num_kv_heads + kvh) * head_dim;
    float dot = 0.0f;
    for (int d = lane; d < head_dim; d += W) dot += qv[d] * __half2float(kv[d]);
    dot = warp_sum<W>(dot);
    if (lane == 0) logits[t] = dot * scale;
  }
  __syncthreads();

  // 2) softmax over ctx.
  float m = -INFINITY;
  for (int t = threadIdx.x; t < ctx; t += blockDim.x) m = fmaxf(m, logits[t]);
  m = block_reduce<W, true>(m, sh);
  float sum = 0.0f;
  for (int t = threadIdx.x; t < ctx; t += blockDim.x) {
    const float e = __expf(logits[t] - m);
    logits[t] = e;
    sum += e;
  }
  sum = block_reduce<W, false>(sum, sh);
  const float inv_sum = 1.0f / sum;

  // 3) out[d] = sum_t p_t * v[t][d]; threads split head_dim.
  float* o = out + ((size_t)s * num_q_heads + h) * head_dim;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int t = 0; t < ctx; ++t) {
      const int phys = table[t / block_size];
      const int off = t % block_size;
      const __half* vv = v_cache + (((size_t)phys * block_size + off) * num_kv_heads + kvh) * head_dim;
      acc += logits[t] * __half2float(vv[d]);
    }
    o[d] = acc * inv_sum;
  }
}
