// SPDX-License-Identifier: Apache-2.0
// models/cpu/llama_cpu_model.h: LlamaCpuModel, the FP32 CPU forward pass of a Llama-layout model
// (Qwen3, Qwen2/2.5, Llama 3): embedding, N decoder layers, final RMSNorm, LM head.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "backends/cpu/attention/paged_kv.h"
#include "backends/cpu/cpu_kernels.h"
#include "models/cpu/contiguous_kv_cache.h"
#include "models/cpu/decoder_layer.h"
#include "models/cpu/weight_store.h"
#include "ulie/gguf.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::cpu {

// Where a traced activation comes from (the forward hooks of the golden files).
enum class TracePoint : uint8_t {
    kEmbedding = 0,    // output of embed_tokens
    kLayerOutput = 1,  // output of decoder layer `layer` (the residual stream)
    kFinalNorm = 2,    // output of the final RMSNorm
};

// Receives activations of every token of a forward step: rows is [n_tokens, hidden]. Debug and
// test hook; the pointer is valid only during the call. layer is -1 except for kLayerOutput.
using TraceFn = std::function<void(TracePoint point, int layer, std::span<const float> rows,
                                   std::size_t n_tokens)>;

// One step over a flattened batch of tokens from many sequences (T14, the vLLM-style batch):
// prefill chunks and decode tokens mixed. Token t is token_ids[t] at positions[t] of the sequence
// in page-table row token_seq[t]; that sequence's earlier positions must already be in the cache
// (written by earlier steps or earlier tokens of this step). The page table is the engine-wide CSR
// export (kv::KvManager::export_csr): row s holds indices[indptr[s] .. indptr[s + 1]).
struct PagedBatch {
    std::span<const int32_t> token_ids;
    std::span<const int32_t> positions;
    std::span<const int32_t> token_seq;
    std::span<const int32_t> indptr;
    std::span<const int32_t> indices;
    // Tokens whose logits are wanted (usually each sequence's last token of the step), in the
    // order the logits are written.
    std::span<const int32_t> logit_tokens;
};

// The layer sizes and the head_dim / 2 RoPE frequencies of a config, shared by the CPU and the GPU
// model. make_inv_freq: kInvalidArgument for an odd head_dim or bad RoPE settings.
LayerShape make_layer_shape(const ModelConfig& config);
Result<std::vector<float>> make_inv_freq(const ModelConfig& config);

// A GGUF model before any weight is read: the open file and the config from its metadata.
struct OpenGguf {
    std::unique_ptr<loader::GgufFile> file;
    ModelConfig config;
};

// Opens `path` and reads its config (gguf_model_config, with the errors of both). Every message
// names the file; one about a kind of GGUF file that ULIE does not run says which kinds it runs.
Result<OpenGguf> open_gguf_model(const std::filesystem::path& path);

class LlamaCpuModel {
public:
    // Reads config.json (models::load_model_config), opens the safetensors weights, validates
    // them and converts them to FP32. Logs one "model loaded" line (weights bytes, load time) to
    // `logger` (nullptr: silent). Errors as load_model_config, WeightSource::open_safetensors and
    // WeightStore::load.
    static Result<LlamaCpuModel> load(const std::filesystem::path& model_dir, Logger* logger);
    // The same with a given kernel table (tests run the blocked GEMM next to BLAS this way). The
    // table must outlive the model.
    static Result<LlamaCpuModel> load(const std::filesystem::path& model_dir, Logger* logger,
                                      const ulie::cpu::CpuKernels& kernels);

    // Loads a llama.cpp GGUF file (T44): config from its metadata (gguf_model_config), every
    // weight dequantised to FP32 once. The tokenizer is not in here: use the matching Hugging
    // Face tokenizer.json. Out of memory is kResourceExhausted.
    static Result<LlamaCpuModel> load_gguf(const std::filesystem::path& gguf_path, Logger* logger,
                                           const ulie::cpu::CpuKernels& kernels);
    // The same for an open file, with the config of open_gguf_model (its stop ids may be changed).
    static Result<LlamaCpuModel> load_gguf(const loader::GgufFile& file, ModelConfig config,
                                           Logger* logger, const ulie::cpu::CpuKernels& kernels);

    // A model from parts (tests build tiny random models this way). kInvalidArgument for a config
    // the CPU path cannot run (odd head_dim, bad RoPE settings).
    static Result<LlamaCpuModel> from_parts(ModelConfig config, WeightStore weights,
                                            const ulie::cpu::CpuKernels& kernels);

    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }

    [[nodiscard]] const WeightStore& weights() const noexcept { return weights_; }

    [[nodiscard]] const ulie::cpu::CpuKernels& kernels() const noexcept { return *kernels_; }

    [[nodiscard]] std::span<const float> inv_freq() const noexcept { return inv_freq_; }

    [[nodiscard]] const LayerShape& layer_shape() const noexcept { return shape_; }

    // Sliding window of each decoder layer (T37, attention_window; 0: full attention).
    [[nodiscard]] std::span<const std::size_t> layer_windows() const noexcept { return windows_; }

    // The window after which KV blocks may be freed (KvManager::free_outside_window): the shared
    // window when every layer uses the same one, else 0 (a full layer still reads old blocks).
    [[nodiscard]] std::size_t kv_free_window() const noexcept;

    // A KV cache for one sequence of up to `capacity` tokens.
    [[nodiscard]] ContiguousKvCache new_cache(std::size_t capacity) const;

    // Runs `ids` at positions cache.length() .. cache.length() + ids.size() - 1, appends their
    // keys and values to the cache, and writes the logits of the last token to `logits`
    // ([vocab_size]). One call for the prefill, then one per decoded token. `trace` (optional)
    // sees the embedding, every layer output and the final norm of all ids.
    // Errors: kInvalidArgument (empty ids, wrong logits size), kOutOfRange (a token id outside
    // the vocabulary, or the cache is full).
    Status forward(std::span<const int32_t> ids, ContiguousKvCache& cache, std::span<float> logits,
                   const TraceFn* trace = nullptr) const;

    // The CPU paged KV storage for this model: num_blocks blocks of block_size tokens, every
    // layer (layout in backends/cpu/attention/paged_kv.h). Errors as CpuPagedKvCache::create.
    [[nodiscard]] Result<ulie::cpu::CpuPagedKvCache> new_paged_cache(std::size_t num_blocks,
                                                                     std::size_t block_size) const;

    // Runs one flattened batch: writes every token's keys and values to its slot in `kv`, runs
    // paged attention per token through the page table, and writes the logits of
    // batch.logit_tokens to `logits` ([logit_tokens.size(), vocab_size], row-major). `trace`
    // (optional) sees all tokens' rows. A sequence's rows are bit-identical whether it runs alone
    // or with others when kernels().gemm is row-invariant (gemm_blocked; OpenBLAS is not), and a
    // sequence alone gives the same bits as forward() on a ContiguousKvCache with any GEMM.
    // Errors: kInvalidArgument (empty batch, mismatched spans, wrong logits size), kOutOfRange (a
    // token id outside the vocabulary, a position past the sequence's blocks, a bad block id or
    // row, a logit token outside the batch).
    Status forward_paged(const PagedBatch& batch, ulie::cpu::CpuPagedKvCache& kv,
                         std::span<float> logits, const TraceFn* trace = nullptr) const;

private:
    LlamaCpuModel(ModelConfig config, WeightStore weights, const ulie::cpu::CpuKernels& kernels,
                  LayerShape shape, std::vector<float> inv_freq);

    ModelConfig config_;
    WeightStore weights_;
    const ulie::cpu::CpuKernels* kernels_;
    LayerShape shape_;
    std::vector<float> inv_freq_;
    std::vector<std::size_t> windows_;  // per layer
};

}  // namespace ulie::models::cpu
