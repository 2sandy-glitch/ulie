// ref.h: plain C++ CPU references (no CUDA/HIP). Used by test_main.cu and cpu_check.cpp.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "half_host.h"

inline void rmsnorm_ref(const float* x, const float* w, float* y, int rows, int hidden, float eps) {
  for (int r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (int i = 0; i < hidden; ++i) ss += (double)x[r * hidden + i] * x[r * hidden + i];
    const float inv = 1.0f / std::sqrt((float)(ss / hidden) + eps);
    for (int i = 0; i < hidden; ++i) y[r * hidden + i] = x[r * hidden + i] * inv * w[i];
  }
}

// CPU twin of rmsnorm_f16_kernel: fp16 bits in, double accumulation, fp16-rounded out.
inline void rmsnorm_f16_ref(const uint16_t* x, const uint16_t* w, float* y, int rows, int hidden, float eps) {
  for (int r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (int i = 0; i < hidden; ++i) { const double v = half_bits_to_float(x[r * hidden + i]); ss += v * v; }
    const float inv = 1.0f / std::sqrt((float)(ss / hidden) + eps);
    for (int i = 0; i < hidden; ++i)
      y[r * hidden + i] = round_f16(half_bits_to_float(x[r * hidden + i]) * inv * half_bits_to_float(w[i]));
  }
}

// What a naive kernel with an fp16 accumulator would compute for the sum of squares of one row.
// Used only to prove the test input really overflows fp16 (so the fp32-accumulation check bites).
inline float sumsq_fp16_accum(const uint16_t* x, int hidden) {
  float acc = 0.0f;
  for (int i = 0; i < hidden; ++i) {
    const float v = half_bits_to_float(x[i]);
    acc = round_f16(acc + round_f16(v * v));
  }
  return acc;
}

// Paged reference: same layout as the kernel, but K/V already as float.
inline void paged_attention_ref(const float* q, const float* k_cache, const float* v_cache,
                                const int* block_tables, const int* context_lens, float* out,
                                int num_seqs, int num_q_heads, int num_kv_heads, int head_dim,
                                int block_size, int max_blocks_per_seq, float scale) {
  const int group = num_q_heads / num_kv_heads;
  for (int s = 0; s < num_seqs; ++s) {
    const int ctx = context_lens[s];
    for (int h = 0; h < num_q_heads; ++h) {
      const int kvh = h / group;
      const float* qv = q + ((size_t)s * num_q_heads + h) * head_dim;
      std::vector<double> p(ctx);
      double m = -INFINITY;
      for (int t = 0; t < ctx; ++t) {
        const int phys = block_tables[s * max_blocks_per_seq + t / block_size];
        const float* kv = k_cache + (((size_t)phys * block_size + t % block_size) * num_kv_heads + kvh) * head_dim;
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) dot += (double)qv[d] * kv[d];
        p[t] = dot * scale;
        m = std::max(m, p[t]);
      }
      double sum = 0.0;
      for (int t = 0; t < ctx; ++t) { p[t] = std::exp(p[t] - m); sum += p[t]; }
      float* o = out + ((size_t)s * num_q_heads + h) * head_dim;
      for (int d = 0; d < head_dim; ++d) {
        double acc = 0.0;
        for (int t = 0; t < ctx; ++t) {
          const int phys = block_tables[s * max_blocks_per_seq + t / block_size];
          const float* vv = v_cache + (((size_t)phys * block_size + t % block_size) * num_kv_heads + kvh) * head_dim;
          acc += p[t] * vv[d];
        }
        o[d] = (float)(acc / sum);
      }
    }
  }
}

// Naive contiguous attention for ONE sequence: k, v are [ctx, num_kv_heads, head_dim].
// Independent of paging; cpu_check.cpp uses it to check paged_attention_ref.
inline void contiguous_attention_ref(const float* q, const float* k, const float* v, float* out,
                                     int ctx, int num_q_heads, int num_kv_heads, int head_dim,
                                     float scale) {
  const int group = num_q_heads / num_kv_heads;
  for (int h = 0; h < num_q_heads; ++h) {
    const int kvh = h / group;
    std::vector<double> p(ctx);
    double m = -INFINITY;
    for (int t = 0; t < ctx; ++t) {
      double dot = 0.0;
      for (int d = 0; d < head_dim; ++d)
        dot += (double)q[h * head_dim + d] * k[((size_t)t * num_kv_heads + kvh) * head_dim + d];
      p[t] = dot * scale;
      m = std::max(m, p[t]);
    }
    double sum = 0.0;
    for (int t = 0; t < ctx; ++t) { p[t] = std::exp(p[t] - m); sum += p[t]; }
    for (int d = 0; d < head_dim; ++d) {
      double acc = 0.0;
      for (int t = 0; t < ctx; ++t) acc += p[t] * v[((size_t)t * num_kv_heads + kvh) * head_dim + d];
      out[h * head_dim + d] = (float)(acc / sum);
    }
  }
}

// Small deterministic RNG so every machine gets the same inputs.
struct Lcg {
  uint64_t s;
  explicit Lcg(uint64_t seed) : s(seed) {}
  float uniform() {  // [-1, 1)
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((s >> 40) & 0xFFFFFF) / (float)0x800000 - 1.0f;
  }
  int below(int n) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (int)((s >> 33) % (uint64_t)n);
  }
};

// Shuffled physical block ids so paging is really exercised (not identity).
inline std::vector<int> make_block_tables(int num_seqs, int max_blocks_per_seq, int num_blocks, Lcg& rng) {
  std::vector<int> ids(num_blocks);
  for (int i = 0; i < num_blocks; ++i) ids[i] = i;
  for (int i = num_blocks - 1; i > 0; --i) std::swap(ids[i], ids[rng.below(i + 1)]);
  std::vector<int> t((size_t)num_seqs * max_blocks_per_seq);
  for (size_t i = 0; i < t.size(); ++i) t[i] = ids[i];
  return t;
}
