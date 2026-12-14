// SPDX-License-Identifier: Apache-2.0
// models/cpu/decoder_layer.h: one Llama-layout decoder layer on the CPU (attention with optional
// q/k/v/o bias and Qwen3 QK-norm, then the SwiGLU MLP, each with a pre-RMSNorm and a residual).
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cpu/attention/paged_kv.h"
#include "backends/cpu/cpu_kernels.h"
#include "models/cpu/aligned_floats.h"
#include "models/cpu/contiguous_kv_cache.h"
#include "models/cpu/weight_store.h"
#include "ulie/status.h"

namespace ulie::models::cpu {

// The sizes every layer shares, taken from ModelConfig.
struct LayerShape {
    std::size_t hidden = 0;
    std::size_t heads = 0;
    std::size_t kv_heads = 0;
    std::size_t head_dim = 0;
    std::size_t intermediate = 0;
    float rms_eps = 1e-6F;
    float attn_scale = 0.0F;  // head_dim^-0.5, rounded to float as transformers does
};

// Scratch buffers for one forward step of up to `tokens` tokens. Reused across layers.
class LayerWorkspace {
public:
    LayerWorkspace(const LayerShape& shape, std::size_t tokens);

    [[nodiscard]] std::size_t tokens() const noexcept { return tokens_; }

    AlignedFloats normed;  // [tokens, hidden]
    AlignedFloats q;       // [tokens, heads * head_dim]
    AlignedFloats k;       // [tokens, kv_heads * head_dim]
    AlignedFloats v;       // [tokens, kv_heads * head_dim]
    AlignedFloats attn;    // [tokens, heads * head_dim]
    AlignedFloats proj;    // [tokens, hidden]
    AlignedFloats gate;    // [tokens, intermediate]
    AlignedFloats up;      // [tokens, intermediate]

private:
    std::size_t tokens_ = 0;
};

// Runs layer `layer` on `n` tokens at positions[0..n) (the cache must hold every earlier position:
// positions[0] == cache.length()). hidden is the residual stream [n, hidden], updated in place.
// Writes this step's keys and values to the cache; the caller advances it after the last layer.
// inv_freq has head_dim / 2 RoPE frequencies.
// `window`: this layer's sliding window (T37, attention_window); 0: full causal attention.
Status decoder_layer_forward(const ulie::cpu::CpuKernels& kernels, const LayerShape& shape,
                             const LayerWeights& weights, const float* inv_freq,
                             const int32_t* positions, std::size_t n, std::size_t layer,
                             ContiguousKvCache& cache, float* hidden, LayerWorkspace& ws,
                             std::size_t window = 0);

// One paged step's per-token inputs, shared by every layer: the flattened batch's positions,
// sequence rows and CSR page table (attention: n_tokens, positions, token_seq, n_seqs, indptr,
// indices; the head sizes, q and out are filled per layer) and the KV slot of each token.
struct PagedLayerStep {
    ulie::cpu::PagedAttentionArgs attention;
    const int64_t* slots = nullptr;  // [n_tokens]
};

// The same layer over a flattened batch of tokens from many sequences (T14): the KV of every
// token goes to its slot in `kv`, then paged attention reads each token's sequence through the
// page table. Every op is the one decoder_layer_forward runs, in the same order, so a sequence
// alone gives bit-identical output through either cache.
Status decoder_layer_forward_paged(const ulie::cpu::CpuKernels& kernels, const LayerShape& shape,
                                   const LayerWeights& weights, const float* inv_freq,
                                   const PagedLayerStep& step, const ulie::cpu::PagedKvLayer& kv,
                                   float* hidden, LayerWorkspace& ws, std::size_t window = 0);

}  // namespace ulie::models::cpu
