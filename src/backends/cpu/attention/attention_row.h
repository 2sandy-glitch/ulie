// SPDX-License-Identifier: Apache-2.0
// attention_row.h: the one per-token attention routine that both the dense attention_causal and
// the paged attention call, so a sequence gives bit-identical output through either cache.
#pragma once

#include <cstddef>

#include "backends/cpu/cpu_kernels.h"

namespace ulie::cpu::detail {

// Attention of one query token over `visible` keys, all heads.
// q_row and out_row are [n_heads, head_dim]. Key j's row (kv_heads * head_dim floats) starts at
// k + rows[j] and its value row at v + rows[j]. scores holds at least `visible` floats.
// Per head h (KV head g = h / (n_heads / n_kv_heads)), in this order:
//   scores[j] = scale * dot(q_h, k_j,g)       j = 0 .. visible - 1
//   softmax(scores)
//   out_h = 0; out_h += scores[j] * v_j,g      j = 0 .. visible - 1 (axpy)
void attend_token(const CpuKernels& kernels, const float* q_row, std::size_t visible,
                  const float* k, const float* v, const std::size_t* rows, std::size_t n_heads,
                  std::size_t n_kv_heads, std::size_t head_dim, float scale, float* scores,
                  float* out_row);

}  // namespace ulie::cpu::detail
