// SPDX-License-Identifier: Apache-2.0
// decoder_layer.cpp: one Llama-layout decoder layer, in the operation order of Hugging Face
// transformers' LlamaDecoderLayer / Qwen2DecoderLayer / Qwen3DecoderLayer (eager attention).

#include "models/cpu/decoder_layer.h"

#include <cstddef>
#include <cstdint>
#include <string>

#include "backends/cpu/attention/paged_kv.h"
#include "backends/cpu/cpu_kernels.h"
#include "models/cpu/linear.h"
#include "ulie/status.h"

namespace ulie::models::cpu {

LayerWorkspace::LayerWorkspace(const LayerShape& shape, std::size_t tokens)
    : normed(tokens * shape.hidden),
      q(tokens * shape.heads * shape.head_dim),
      k(tokens * shape.kv_heads * shape.head_dim),
      v(tokens * shape.kv_heads * shape.head_dim),
      attn(tokens * shape.heads * shape.head_dim),
      proj(tokens * shape.hidden),
      gate(tokens * shape.intermediate),
      up(tokens * shape.intermediate),
      tokens_(tokens) {
}

namespace {

// RMSNorm, q/k/v projections (+ bias), per-head QK RMSNorm (Qwen3), RoPE: fills ws.q, ws.k, ws.v
// for n tokens. Row-wise ops and GEMMs only, so each token's rows depend on that token alone when
// the GEMM is row-invariant (gemm_blocked; see docs/design/modules/backend-cpu.md).
void attention_inputs(const ulie::cpu::CpuKernels& kernels, const LayerShape& s,
                      const LayerWeights& w, const float* inv_freq, const int32_t* positions,
                      std::size_t n, const float* hidden, LayerWorkspace& ws) {
    const std::size_t q_dim = s.heads * s.head_dim;
    const std::size_t kv_dim = s.kv_heads * s.head_dim;
    kernels.rms_norm(hidden, w.input_norm, ws.normed.data(), n, s.hidden, s.rms_eps);
    linear(kernels, ws.normed.data(), n, s.hidden, w.q_proj, w.q_bias, q_dim, ws.q.data());
    linear(kernels, ws.normed.data(), n, s.hidden, w.k_proj, w.k_bias, kv_dim, ws.k.data());
    linear(kernels, ws.normed.data(), n, s.hidden, w.v_proj, w.v_bias, kv_dim, ws.v.data());
    if (w.q_norm != nullptr) {
        kernels.rms_norm(ws.q.data(), w.q_norm, ws.q.data(), n * s.heads, s.head_dim, s.rms_eps);
    }
    if (w.k_norm != nullptr) {
        kernels.rms_norm(ws.k.data(), w.k_norm, ws.k.data(), n * s.kv_heads, s.head_dim, s.rms_eps);
    }
    kernels.rope(ws.q.data(), n, s.heads, s.head_dim, positions, inv_freq);
    kernels.rope(ws.k.data(), n, s.kv_heads, s.head_dim, positions, inv_freq);
}

// o_proj (+ bias) of ws.attn, residual add, then the MLP block: RMSNorm,
// down(silu(gate(x)) * up(x)), residual add.
void attention_output_and_mlp(const ulie::cpu::CpuKernels& kernels, const LayerShape& s,
                              const LayerWeights& w, std::size_t n, float* hidden,
                              LayerWorkspace& ws) {
    const std::size_t q_dim = s.heads * s.head_dim;
    linear(kernels, ws.attn.data(), n, q_dim, w.o_proj, w.o_bias, s.hidden, ws.proj.data());
    kernels.add(hidden, ws.proj.data(), hidden, n * s.hidden);
    kernels.rms_norm(hidden, w.post_norm, ws.normed.data(), n, s.hidden, s.rms_eps);
    linear(kernels, ws.normed.data(), n, s.hidden, w.gate_proj, nullptr, s.intermediate,
           ws.gate.data());
    linear(kernels, ws.normed.data(), n, s.hidden, w.up_proj, nullptr, s.intermediate,
           ws.up.data());
    kernels.silu_mul(ws.gate.data(), ws.up.data(), ws.gate.data(), n * s.intermediate);
    linear(kernels, ws.gate.data(), n, s.intermediate, w.down_proj, nullptr, s.hidden,
           ws.proj.data());
    kernels.add(hidden, ws.proj.data(), hidden, n * s.hidden);
}

Status check_tokens(std::size_t n, const LayerWorkspace& ws) {
    if (n == 0 || n > ws.tokens()) {
        return Status::invalid_argument("decoder layer: " + std::to_string(n) +
                                        " tokens for a workspace of " +
                                        std::to_string(ws.tokens()));
    }
    return {};
}

}  // namespace

Status decoder_layer_forward(const ulie::cpu::CpuKernels& kernels, const LayerShape& s,
                             const LayerWeights& w, const float* inv_freq, const int32_t* positions,
                             std::size_t n, std::size_t layer, ContiguousKvCache& cache,
                             float* hidden, LayerWorkspace& ws, std::size_t window) {
    ULIE_RETURN_IF_ERROR(check_tokens(n, ws));
    const std::size_t past = cache.length();
    attention_inputs(kernels, s, w, inv_freq, positions, n, hidden, ws);
    // Causal GQA over the cached past plus this step.
    ULIE_RETURN_IF_ERROR(cache.write(layer, past, ws.k.data(), ws.v.data(), n));
    const ulie::cpu::AttentionShape shape{.n_q = n,
                                          .n_kv = past + n,
                                          .n_heads = s.heads,
                                          .n_kv_heads = s.kv_heads,
                                          .head_dim = s.head_dim,
                                          .scale = s.attn_scale,
                                          .window = window};
    ULIE_RETURN_IF_ERROR(ulie::cpu::attention_causal(kernels, shape, ws.q.data(), cache.keys(layer),
                                                     cache.values(layer), ws.attn.data()));
    attention_output_and_mlp(kernels, s, w, n, hidden, ws);
    return {};
}

Status decoder_layer_forward_paged(const ulie::cpu::CpuKernels& kernels, const LayerShape& s,
                                   const LayerWeights& w, const float* inv_freq,
                                   const PagedLayerStep& step, const ulie::cpu::PagedKvLayer& kv,
                                   float* hidden, LayerWorkspace& ws, std::size_t window) {
    const std::size_t n = step.attention.n_tokens;
    ULIE_RETURN_IF_ERROR(check_tokens(n, ws));
    attention_inputs(kernels, s, w, inv_freq, step.attention.positions, n, hidden, ws);
    ULIE_RETURN_IF_ERROR(ulie::cpu::paged_kv_write(kv, step.slots, n, ws.k.data(), ws.v.data()));
    ulie::cpu::PagedAttentionArgs args = step.attention;
    args.n_heads = s.heads;
    args.n_kv_heads = s.kv_heads;
    args.head_dim = s.head_dim;
    args.scale = s.attn_scale;
    args.q = ws.q.data();
    args.out = ws.attn.data();
    args.window = window;
    ULIE_RETURN_IF_ERROR(ulie::cpu::paged_attention(kernels, args, kv));
    attention_output_and_mlp(kernels, s, w, n, hidden, ws);
    return {};
}

}  // namespace ulie::models::cpu
