// SPDX-License-Identifier: Apache-2.0
// gpu_ops.h: the maths ops of the GPU backend (CUDA or HIP build), callable from outside
// src/backends/: no vendor headers. Every pointer in the arguments is device memory of `device`;
// work is queued on `stream` and is done when the stream is synchronized.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "ops/device.h"
#include "ops/gemm_args.h"
#include "ops/gemm_q4_args.h"
#include "ops/op_kind.h"
#include "ops/ops_registry.h"
#include "ulie/dtype.h"
#include "ulie/status.h"

namespace ulie::gpu {

// C = alpha * op(A) * op(B) + beta * C, row-major (ops/gemm_args.h), through the vendor BLAS
// loaded at run time (RFC-0003). kUnsupported when no BLAS was loaded; kInvalidArgument for a
// device of another backend, a leading dimension too small, or sizes over INT_MAX.
Status gemm_vendor(ops::Device& device, const ops::GemmArgs& g, ops::Stream& stream);

// The same with ULIE's own tiled FP32 kernel: always available, correct, not tuned.
Status gemm_generic(ops::Device& device, const ops::GemmArgs& g, ops::Stream& stream);

// ---- 16-bit weights (#59, ST8): blas/gpu_gemm_w16.cu, kernels/weights16.cu ----------------------

// C[m, n] = A[m, k] * W[n, k]^T + beta * C, row-major: the projection of a linear layer with FP32
// activations A and FP32 output C, and weights W stored as 16-bit bit patterns (w_dtype kBF16 or
// kF16). Products are summed in FP32.
struct GemmW16Args {
    size_t m = 0;
    size_t n = 0;
    size_t k = 0;
    const float* a = nullptr;
    size_t lda = 0;  // >= k
    const uint16_t* w = nullptr;
    size_t ldw = 0;  // >= k
    DType w_dtype = DType::kBF16;
    float beta = 0.0F;  // 0: C is only written; 1: C holds the bias already
    float* c = nullptr;
    size_t ldc = 0;  // >= n
    // Vendor path only: scratch of at least m * k uint16_t. A is rounded to w_dtype into it,
    // because the vendor 16-bit GEMM (cublasGemmEx / hipblasGemmEx) takes both inputs in 16 bits.
    uint16_t* a16 = nullptr;
};

// Through the vendor GemmEx (tensor cores where the device has them). kUnsupported when no BLAS
// was loaded or it has no GemmEx; kInvalidArgument for bad sizes, a null scratch or a w_dtype
// that is not 16-bit.
Status gemm_w16_vendor(ops::Device& device, const GemmW16Args& g, ops::Stream& stream);

// ULIE's own tiled kernel: reads W in 16 bits and A in FP32 (A is not rounded), sums in FP32.
// Always available; a16 is not used.
Status gemm_w16_generic(ops::Device& device, const GemmW16Args& g, ops::Stream& stream);

// out[t, :] = widen(table[ids[t], :]) for a 16-bit table (w_dtype kBF16 or kF16); otherwise as
// embedding() below.
Status embedding_w16(ops::Device& device, const uint16_t* table, DType w_dtype, size_t vocab,
                     size_t dim, const int32_t* ids, size_t n_ids, float* out, unsigned* bad_ids,
                     ops::Stream& stream);

// ---- INT8 weights (#50, T39, RFC-0007; kernels/weights_q8.cu) ----------

// Values per scale: models/quantize_q8.h makes the weights.
inline constexpr size_t kQ8Group = 32;

// C [m, n] = A [m, k] * W^T + beta * C, A and C in FP32. W is packed INT8: n rows of k values
// rounded up to whole groups of kQ8Group, value = w * scale of its group (FP16 bits).
struct GemmQ8Args {
    size_t m = 0;
    size_t n = 0;
    size_t k = 0;
    const float* a = nullptr;
    size_t lda = 0;  // >= k
    const int8_t* w = nullptr;
    const uint16_t* scale = nullptr;
    float beta = 0.0F;  // 0: C is only written
    float* c = nullptr;
    size_t ldc = 0;  // >= n
};

// Reads the packed weights directly, once per 8 rows of A, and sums in FP32: for decode and small
// batches. kInvalidArgument for null buffers and bad sizes.
Status gemm_q8(ops::Device& device, const GemmQ8Args& g, ops::Stream& stream);

// out [rows, k] = w * scale in FP32, packed: large batches widen some rows, then use an FP32 GEMM.
Status dequant_q8(ops::Device& device, const int8_t* w, const uint16_t* scale, size_t rows,
                  size_t k, float* out, ops::Stream& stream);

// ---- INT4 weights (T47, T48, RFC-0008; kernels/weights_q4.cu) ----------

using Q4Weights = ops::Q4Weights;
using GemmQ4Args = ops::GemmQ4Args;

// "q4_direct": C = A * W^T + beta * C straight from the packed weights, which are read once per 8
// rows of A, summed in FP32: for decode and small batches. kInvalidArgument for null buffers, bad
// sizes and weights that ops::q4_problem refuses.
Status gemm_q4_direct(ops::Device& device, const GemmQ4Args& g, ops::Stream& stream);

// The FP32 values that a model widens at a time (32 MB of scratch memory).
inline constexpr size_t kWidenFloats = size_t{1} << 23;

// Scratch memory and the FP32 GEMM for gemm_q4_widen.
struct Q4WidenWork {
    float* rows = nullptr;  // device memory for `floats` values, at least one row of W
    size_t floats = 0;
    bool vendor = false;  // gemm_vendor, else gemm_generic
};

// "q4_widen": the same product for large batches. Widens as many rows of W as fit into the scratch
// memory, multiplies them with the FP32 GEMM, and goes on with the next rows. Errors: those of
// gemm_q4_direct and of the GEMM; kInvalidArgument when the scratch holds less than a row.
Status gemm_q4_widen(ops::Device& device, const GemmQ4Args& g, const Q4WidenWork& work,
                     ops::Stream& stream);

// Scratch memory and the 16-bit GEMM for gemm_q4_widen_bf16.
struct Q4WidenBf16Work {
    uint16_t* rows = nullptr;  // device memory for `values` values, at least one row of W
    size_t values = 0;
    uint16_t* a16 = nullptr;  // vendor only: g.m * g.w.k values, for A in BF16
    bool vendor = false;      // gemm_w16_vendor, else gemm_w16_generic
};

// "q4_widen_bf16" (T48): as gemm_q4_widen, with the rows widened to BF16 for the 16-bit GEMM, so
// that the vendor's can use tensor cores. Rounds the weights, and with the vendor GEMM also A.
Status gemm_q4_widen_bf16(ops::Device& device, const GemmQ4Args& g, const Q4WidenBf16Work& work,
                          ops::Stream& stream);

// The 16-bit values of scratch memory that gemm_q4_tensor_core needs for m rows of k columns: A in
// BF16, padded to whole tiles.
constexpr size_t q4_tile_values(size_t m, size_t k) noexcept {
    return ((m + 15) / 16 * 16) * ((k + 31) / 32 * 32);
}

// "q4_tensor_core" (T48; kernels/weights_q4_tensor_core.cu): the same product for large batches on
// NVIDIA tensor cores. Rounds A to BF16 into `tiles`, reads the packed weights once per 64 rows of
// A, and sums each group in FP32. kUnsupported, with the reason, on a device that lacks
// ops::kQ4TensorCoreNeeds: sm_75 and every AMD GPU. kInvalidArgument: as gemm_q4_direct, and for a
// stride that is not a multiple of 32, codes that are not aligned to 8 bytes, and scratch memory
// with fewer than q4_tile_values(g.m, g.w.k) values or not aligned to 16 bytes.
Status gemm_q4_tensor_core(ops::Device& device, const GemmQ4Args& g, std::span<uint16_t> tiles,
                           ops::Stream& stream);

// out [rows, k] = rows first_row to first_row + rows - 1 of W in FP32, exactly as
// cpu::dequant_q4_ref.
Status dequant_q4(ops::Device& device, const Q4Weights& w, size_t first_row, size_t rows,
                  float* out, ops::Stream& stream);

// The same rows in BF16: the FP32 value rounded once, to nearest even.
Status dequant_q4_bf16(ops::Device& device, const Q4Weights& w, size_t first_row, size_t rows,
                       uint16_t* out, ops::Stream& stream);

// ---- Kernels of T22 (kernels/basic_ops.cu), FP32, each the GPU form of its CPU twin -------------

// out[t, :] = table[ids[t], :]. An id outside [0, vocab) gives a zero row and adds 1 to *bad_ids
// (device memory; may be null), because a kernel cannot fail one token at a time.
Status embedding(ops::Device& device, const float* table, size_t vocab, size_t dim,
                 const int32_t* ids, size_t n_ids, float* out, unsigned* bad_ids,
                 ops::Stream& stream);

// y = x / sqrt(mean(x^2) + eps) * w per row of n.
Status rms_norm(ops::Device& device, const float* x, const float* w, float* y, size_t rows,
                size_t n, float eps, ops::Stream& stream);

// Copies `bytes` from device memory `src` to device memory `dst` on `stream` (the vendor copy, no
// ULIE kernel). The device-to-device bandwidth probe of `ulie bench` (T29).
Status copy_device(ops::Device& device, void* dst, const void* src, size_t bytes,
                   ops::Stream& stream);

// out = a + b.
Status add(ops::Device& device, const float* a, const float* b, float* out, size_t n,
           ops::Stream& stream);

// out = silu(gate) * up = gate / (1 + exp(-gate)) * up.
Status silu_mul(ops::Device& device, const float* gate, const float* up, float* out, size_t n,
                ops::Stream& stream);

// Rotary embedding in place, half-rotation (neox) layout; x is [n_tokens, n_heads, head_dim],
// positions[n_tokens], inv_freq[head_dim / 2] (from rope_inv_freq). head_dim must be even.
Status rope(ops::Device& device, float* x, size_t n_tokens, size_t n_heads, size_t head_dim,
            const int32_t* positions, const float* inv_freq, ops::Stream& stream);

// ---- Kernels of T23 (kernels/paged_attention.cu): paged KV write and paged decode attention ----

// One layer of paged KV storage in device memory, the CPU layout (D30,
// backends/cpu/attention/paged_kv.h): [num_blocks][block_size][kv_heads][head_dim] floats for k and
// for v; block b, offset r is row b * block_size + r.
struct PagedKvView {
    float* k = nullptr;
    float* v = nullptr;
    size_t num_blocks = 0;
    size_t block_size = 0;
    size_t kv_heads = 0;
    size_t head_dim = 0;
    // int8 storage (ST2), the format of cpu::PagedKvInt8Layer: when v8 is set, the KV write
    // converts into these and the attention kernels read them; k and v are not used.
    uint16_t* k16 = nullptr;   // FP16 bits, [num_blocks][block_size][kv_heads][head_dim]
    int8_t* v8 = nullptr;      // the same shape
    float* v_scale = nullptr;  // [num_blocks][block_size][kv_heads]

    // Every buffer of the storage in use is set.
    [[nodiscard]] bool has_storage() const noexcept {
        return v8 != nullptr ? k16 != nullptr && v_scale != nullptr : k != nullptr && v != nullptr;
    }
};

// The largest head_dim paged_attention takes (every supported model family is at or under it).
inline constexpr size_t kMaxPagedHeadDim = 256;

// Copies row t of k and v ([n, kv_heads, head_dim]) into slot slots[t]. A slot outside the layer
// is skipped and adds 1 to *bad_slots (device memory; may be null). Unlike the CPU twin, which
// stops at the first bad slot, the other rows are still written.
Status paged_kv_write(ops::Device& device, const PagedKvView& kv, const int64_t* slots, size_t n,
                      const float* k, const float* v, unsigned* bad_slots, ops::Stream& stream);

// Copies block src's keys and values into block dst of the layer (kernels/kv_copy.cu, ST3), queued
// on `stream` in call order. kOutOfRange for a block outside the layer.
Status paged_kv_copy_block(ops::Device& device, const PagedKvView& kv, size_t src, size_t dst,
                           ops::Stream& stream);

// The arguments of cpu::PagedAttentionArgs, every pointer in device memory.
struct PagedAttentionArgs {
    size_t n_tokens = 0;
    size_t n_heads = 0;
    size_t n_kv_heads = 0;
    size_t head_dim = 0;
    float scale = 0.0F;
    const float* q = nullptr;            // [n_tokens, n_heads, head_dim]
    float* out = nullptr;                // [n_tokens, n_heads, head_dim]
    const int32_t* positions = nullptr;  // [n_tokens]
    const int32_t* token_seq = nullptr;  // [n_tokens], each < n_seqs
    size_t n_seqs = 0;
    const int32_t* indptr = nullptr;   // [n_seqs + 1], CSR page table
    const int32_t* indices = nullptr;  // block ids
    // Sliding window (T38): a query at position p sees keys max(0, p - window + 1) .. p, as
    // cpu::PagedAttentionArgs::window. 0: full causal attention.
    size_t window = 0;
};

// Paged causal grouped-query attention, the GPU form of cpu::paged_attention: token t sees its
// sequence's keys at positions 0 .. positions[t], or only the last `window` of them. Block ids
// wholly before a token's window are never read or checked, so they may be freed (-1). One block
// per (token, head), online softmax over the keys, so it serves decode (one token per sequence) at
// any context length; for long contexts see paged_attention_split. A token whose page-table row,
// position or block ids are invalid gets a zero output and adds 1 to *bad_tokens (device memory;
// may be null). kInvalidArgument for bad shapes, head_dim over kMaxPagedHeadDim, or null buffers.
Status paged_attention(ops::Device& device, const PagedAttentionArgs& args, const PagedKvView& kv,
                       unsigned* bad_tokens, ops::Stream& stream);

// ---- Split-KV decode attention (ST7, D48) ------------------------------------------------------

// Workspace and split size of paged_attention_split.
struct SplitKvWork {
    float* partial = nullptr;  // device memory, `capacity` floats
    size_t capacity = 0;       // >= n_tokens * n_heads * splits * (head_dim + 2)
    size_t max_splits = 0;     // most splits per token
    size_t chunk = 0;          // keys per split before the cap: a context of at most chunk keys
                               // is not split
    // Device memory holding split_kv_len() for this step; null: passed to the kernel by value. A
    // captured graph needs it, because the length grows with the context while the graph is kept.
    const uint32_t* split_len = nullptr;
};

// The number of splits paged_attention_split uses for a step whose longest visible context is
// `max_visible` keys: 1 when it fits one chunk, else ceil(max_visible / chunk) up to max_splits.
size_t split_kv_count(const SplitKvWork& work, size_t max_visible);

// Keys per range: ceil(max_visible / split_kv_count()).
size_t split_kv_len(const SplitKvWork& work, size_t max_visible);

// paged_attention with each token's keys cut into split_kv_count() ranges of
// ceil(max_visible / splits) keys: one block per (token, head, range), each writing an
// unnormalized partial softmax result to work.partial, then one merge block per (token, head)
// combines them exactly (the same rescaling as the warp merge). One split: paged_attention itself.
// `max_visible` must be at least every token's number of visible keys, min(positions[t] + 1,
// window) (keys past it are not read); each token's ranges start at its first visible key. Bad
// tokens as in paged_attention. kInvalidArgument for a missing or too small workspace and the shape
// checks of paged_attention.
Status paged_attention_split(ops::Device& device, const PagedAttentionArgs& args,
                             const PagedKvView& kv, const SplitKvWork& work, size_t max_visible,
                             unsigned* bad_tokens, ops::Stream& stream);

// ---- Simple paged prefill attention of T24 (kernels/paged_attention.cu) -------------------------

// Query tokens per prefill tile.
inline constexpr int32_t kPrefillTile = 8;

// Tokens [first_token, first_token + n_tokens) of the flattened batch, all of one sequence;
// n_tokens in [1, kPrefillTile] (more are ignored).
struct PrefillTile {
    int32_t first_token = 0;
    int32_t n_tokens = 0;
};

// The same attention as paged_attention, for prefill: the tiles (built on the host from the
// scheduled chunks) let up to kPrefillTile tokens of one sequence share every key read. Tokens no
// tile covers are not written. A token that is invalid, or not of its tile's first token's
// sequence, gets a zero output and adds 1 to *bad_tokens. Correct first, not fast (no tensor
// cores, no split-KV); the FlashAttention-style kernel is T54.
Status paged_prefill_attention(ops::Device& device, const PagedAttentionArgs& args,
                               const PagedKvView& kv, const PrefillTile* tiles, size_t n_tiles,
                               unsigned* bad_tokens, ops::Stream& stream);

// ---- The GPU sampler of T24 (kernels/sampler.cu) ------------------------------------------------

// One row's sampling settings, from a validated sampler::SamplingParams and its DrawKey.
struct SampleRow {
    float temperature = 1.0F;  // used when greedy == 0
    int32_t top_k = 0;         // <= 0: off
    float top_p = 1.0F;        // >= 1: off
    float min_p = 0.0F;        // <= 0: off
    uint8_t greedy = 0;        // non-zero: arg-max, ties to the lowest id
    double u = 0.0;            // sampler::uniform_double(key), in [0, 1)
    int32_t bias_begin = 0;    // this row's logit-bias entries: [bias_begin, bias_end)
    int32_t bias_end = 0;
};

// Sampler results that are not token ids (the request ends, as with the CPU sampler's errors).
inline constexpr int32_t kSampleNonFinite = -1;    // a NaN or infinite logit
inline constexpr int32_t kSampleNoneAllowed = -2;  // the mask allows no token

// Picks one token per row of logits ([n_rows, vocab], FP32) with the CPU sampler's chain
// (sampler/sampler.h): mask and logit bias, then greedy arg-max, or temperature -> top-k ->
// top-p -> min-p -> inverse-CDF draw with rows[r].u. allowed is [n_rows, vocab] bytes or null
// (every token allowed); bias_ids / bias_values hold every row's bias entries (null when none).
// work is [n_rows, vocab] floats of scratch; out[r] gets the token id or a kSample* code. Ties
// and cuts follow the CPU rules exactly; probability sums are in double but in another order, so
// a draw can differ only when u * total lands within rounding of a boundary.
Status sample(ops::Device& device, const float* logits, size_t n_rows, size_t vocab,
              const SampleRow* rows, const int32_t* bias_ids, const float* bias_values,
              const uint8_t* allowed, float* work, int32_t* out, ops::Stream& stream);

// Adds this backend's entries to `registry`: gemm "cublas" / "hipblas" at rank 1 when the vendor
// BLAS loaded, and "generic" at rank 3 for gemm, embedding, rms_norm, add, silu_mul and rope, all
// FP32; plus bf16 and f16 entries for gemm (vendor when it has GemmEx, and generic) and embedding,
// an i8 gemm, and the i4 gemms "q4_tensor_core" (rank 2, needs BF16 tensor cores), "q4_widen",
// "q4_direct" and "q4_widen_bf16" (rank 3; ops/q4_pick.h chooses between them).
void register_gpu_ops(ops::OpsRegistry& registry);

// The ops the GPU forward (models/gpu) selects from the registry. Attention and its softmax run in
// the paged-attention kernel and sampling in the GPU sampler, so softmax, dot, axpy and argmax have
// no GPU entry and are not needed; `ulie doctor` checks a GPU against this list.
inline constexpr std::array<ops::OpKind, 6> kForwardOps = {
    ops::OpKind::kEmbedding, ops::OpKind::kRmsNorm, ops::OpKind::kRope,
    ops::OpKind::kSiluMul,   ops::OpKind::kAdd,     ops::OpKind::kGemm};

}  // namespace ulie::gpu
