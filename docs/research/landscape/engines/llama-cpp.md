# Engine deep dive: llama.cpp / ggml

**Status:** researched 2026-11-25 (draft, awaiting owner review) · **Builds on:** the earlier
teardown [../../engines/llama-cpp.md](../../engines/llama-cpp.md) (24 Nov 2026), which holds the
R1-R7 evidence. This note goes deeper on how the engine works, how to study it hands-on, and what
ULIE should take. Source code was read from a shallow clone of `master` at commit
[`2d5b3dd`](https://github.com/ggml-org/llama.cpp/commit/2d5b3ddde360cbcefc641cc46cd9e00d700f277a)
(committed 2026-11-25), called "@2d5b3dd" below. "Own reading" means I read the code myself;
nobody else has confirmed it.

## 1. Plain-English summary
- **What it is.** A C/C++ engine that runs LLMs on almost any hardware: laptops, phones, Macs,
  NVIDIA, AMD and Intel GPUs, and NPUs. It ships as one binary with an MIT licence.
- **Three layers.** `ggml` is a tensor library with pluggable hardware backends. `libllama` loads
  models and runs them (GGUF, about 190 architectures, KV cache, sampling). `llama-server` and
  `llama-cli` are the apps on top.
- **GGUF is its file format.** One file holds the weights, the tokenizer, the chat template and
  all settings. Most local-LLM tools (Ollama, LM Studio, LocalAI) read GGUF and use llama.cpp
  underneath.
- **k-quants made it famous.** A "Q4_K_M" file stores most weights in about 4.5 bits, so an 8B model
  drops from about 15 GiB to about 4.6 GiB. Decode is memory-bound, so smaller weights also mean
  faster tokens.
- **CPU/GPU offload is a first-class feature.** `-ngl N` puts N layers on the GPU and keeps the rest
  on the CPU. A scheduler splits each compute graph across devices automatically.
- **The server is built for a few users.** It has slots, continuous batching, a shared KV pool,
  prompt caching and speculative decoding. But one thread runs the loop, and published tests show
  throughput staying flat as users grow, while vLLM keeps rising.
- **It is now v1.x and backed by Hugging Face.** v1.0.0 (13 Nov 2026) promised semantic versioning
  for the C API. Master already says 1.1.0.
- **For ULIE:** copy its backend interface shape, its GGUF block layouts and its CPU tricks; use it
  as the CPU and single-user baseline; beat it on concurrency with our own scheduler and paged KV.

**Everyday analogy.** llama.cpp is a **folding camping stove**. It packs into one small bag (one
binary, one GGUF file), runs on whatever fuel you have (CPU, any GPU), and cooks a great meal for
one or two people. A restaurant kitchen (vLLM) is bigger and harder to set up, but it feeds a
hundred people at once. ULIE wants the stove's portability with more of the kitchen's throughput.

## 2. Facts
| Item | Value | Source |
|---|---|---|
| Maker | ggml-org (Georgi Gerganov and community); the ggml.ai team joined Hugging Face on 20 Feb 2026 | [HF blog v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1), [Simon Willison](https://simonwillison.net/2026/Feb/20/ggmlai-joins-hugging-face/) (checked 2026-11-25; governance via secondary source) |
| Licence | MIT (llama.cpp and ggml) | [repo](https://github.com/ggml-org/llama.cpp) (checked 2026-11-25) |
| Languages | C and C++ (core, server), CUDA/HIP/Metal/Vulkan GLSL/SYCL for kernels, Python for converters (`convert_hf_to_gguf.py`, `gguf-py`), TypeScript/Svelte for the web UI | repo tree @2d5b3dd |
| Latest version | Tag **v1.0.0** (13 Nov 2026) is the only semver tag. Master's `CMakeLists.txt` says **1.1.0** (unreleased). Nightly builds tagged `bNNNNN`; newest seen **b12728 (25 Nov 2026)** | [HF blog](https://huggingface.co/blog/ggml-org/llama-cpp-v1), [releases](https://github.com/ggml-org/llama.cpp/releases), `git ls-remote --tags` (checked 2026-11-25) |
| GitHub activity | 136.2k stars, 26.1k forks, 12,757 commits, 694 open issues, about 2k open PRs; several nightly builds per day | [repo](https://github.com/ggml-org/llama.cpp), [releases](https://github.com/ggml-org/llama.cpp/releases) (checked 2026-11-25) |
| Main use case | Local and edge inference, single-user or small-team serving, quantized models on small hardware | [Red Hat comparison](https://developers.redhat.com/articles/2025/09/30/vllm-or-llamacpp-choosing-right-llm-inference-engine-your-use-case) (checked 2026-11-25) |
| Prebuilt binaries (b12728) | Linux CPU x64/arm64/s390x, Vulkan, CUDA 12.8 and 13.5, ROCm 10.0, OpenVINO, SYCL FP32/FP16, Snapdragon; Windows CPU, CUDA 12.4/13.5, Vulkan, OpenCL Adreno, OpenVINO, SYCL, ROCm; macOS, iOS, Android | [releases](https://github.com/ggml-org/llama.cpp/releases) (checked 2026-11-25) |
| Distribution | Docker, Debian, Homebrew, conda-forge, MacPorts, Winget, XCFramework; desktop apps for macOS and Windows | [HF blog](https://huggingface.co/blog/ggml-org/llama-cpp-v1) (checked 2026-11-25) |

## 3. Architecture

```
 clients (OpenAI SDK, Anthropic SDK, curl, web UI)
        │ HTTP/SSE
 ┌──────▼─────────────────────────────────────────────────────────────────┐
 │ llama-server  (tools/server/)                                          │
 │  server-http (cpp-httplib threads) → server-chat / server-schema (Jinja, │
 │  tools, JSON schema→GBNF) → server-queue → server-context (ONE loop)    │
 │  server-slot-sched (prompt cache, slot choice) · server-models (router) │
 ├────────────────────────────────────────────────────────────────────────┤
 │ common/  arg parsing, chat parsers, speculative.cpp, sampling helpers   │
 ├────────────────────────────────────────────────────────────────────────┤
 │ libllama (src/)                                                         │
 │  llama-model-loader (GGUF + mmap) · llama-arch (registry) · src/models/ │
 │  (189 per-arch graph builders) · llama-graph · llama-context (decode)   │
 │  llama-batch (ubatch split) · llama-kv-cache / -iswa / recurrent /      │
 │  hybrid memory · llama-vocab · llama-sampler · llama-grammar · moe-cache│
 ├────────────────────────────────────────────────────────────────────────┤
 │ ggml (ggml/)  tensors + ~120 ops · ggml-alloc · gguf.cpp                │
 │  ggml-backend.cpp: ggml_backend_sched (split graph, copies, fallback)   │
 ├────────────────────────────────────────────────────────────────────────┤
 │ backends: CPU (SIMD, AMX, KleidiAI, llamafile sgemm, repack) · CUDA     │
 │  (+HIP, MUSA via headers) · Vulkan · Metal · SYCL · OpenCL · CANN ·     │
 │  OpenVINO · WebGPU · Hexagon · BLAS · RPC · ZenDNN · zDNN · meta (TP)   │
 └────────────────────────────────────────────────────────────────────────┘
```

**Request lifecycle in `llama-server`** (own reading of `tools/server/` @2d5b3dd, plus the
[server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), checked 2026-11-25):

| Step | What happens | Where |
|---|---|---|
| 1 | An HTTP worker thread receives `POST /v1/chat/completions` and checks the API key | `server-http.cpp` |
| 2 | Messages go through the model's Jinja chat template; tools and JSON schema become a GBNF grammar | `server-chat.cpp`, `server-schema.cpp`, `common/chat.cpp` |
| 3 | The prompt is tokenized; a `server_task` is pushed onto the queue | `server-task.cpp`, `server-queue.cpp` |
| 4 | The single loop thread picks a slot. It prefers the slot (or host-RAM cache entry) whose cached prompt shares the longest prefix | `server-slot-sched.cpp` (`server_prompt_cache::load`, `get_reuse`) |
| 5 | Each loop iteration (`update_slots`) builds **one shared batch**: one token for each decoding slot, plus prompt chunks for slots still in prefill, up to `n_batch` | `server-context.cpp` |
| 6 | `llama_decode` splits the batch into micro-batches (`n_ubatch`), finds KV cells for them, builds a ggml graph per micro-batch and runs it through the scheduler | `src/llama-context.cpp`, `llama-batch.cpp`, `llama-kv-cache.cpp`, `llama-graph.cpp` |
| 7 | `ggml_backend_sched` assigns each node to a device, inserts copies, and calls each backend's `graph_compute` (CUDA may replay a captured CUDA graph) | `ggml/src/ggml-backend.cpp`, `ggml-cuda/ggml-cuda.cu` |
| 8 | Logits come back; the sampler chain runs per slot (penalties, top-k/p, min-p, temperature, grammar); speculative drafts are checked if enabled | `src/llama-sampler.cpp`, `common/speculative.cpp` |
| 9 | The token is detokenized, stop strings are checked, and a result goes to the response queue; the HTTP thread writes an SSE chunk | `server-stream.cpp`, `server-queue.cpp` |
| 10 | On finish, the slot's prompt state can be saved into the host-RAM prompt cache (`--cache-ram`) for later reuse | `server-slot-sched.cpp` |

## 4. Key techniques and how llama.cpp implements them

| Technique | How llama.cpp does it | Source pointer @2d5b3dd |
|---|---|---|
| **GGUF loading** | Header, key-value metadata, tensor infos, aligned data. Weights are mmap'd, so loading is near-instant and the OS page cache shares them between processes | `ggml/src/gguf.cpp`, `src/llama-model-loader.cpp`, `src/llama-mmap.cpp`; [GGUF spec](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) |
| **Block quantization (k-quants, i-quants)** | Weights in blocks of 32 or 256 with small per-block scales. Quantize offline; dequantize inside the matmul kernel (never to a full FP16 copy) | `ggml/src/ggml-common.h` (block structs), `ggml/src/ggml-quants.c`, `src/llama-quant.cpp` (Q4_K_M mix rules) |
| **Importance matrix** | Run calibration text, record activation statistics per weight column, weight quantization error by importance | `tools/imatrix/imatrix.cpp` |
| **KV cache ("cells", not pages)** | Per layer one K and one V tensor. A pool of cells, one per token position; each cell records its position and a bitset of sequences using it. In effect paging with a page size of one token | `src/llama-kv-cache.cpp`, `src/llama-kv-cells.h` |
| **Other memory types** | Sliding-window (`iswa`), recurrent (Mamba/RWKV), hybrid, DeepSeek sparse attention variants | `src/llama-kv-cache-iswa.cpp`, `llama-memory-recurrent.cpp`, `llama-memory-hybrid*.cpp`, `llama-kv-cache-dsa*.cpp` |
| **Continuous batching** | On by default (`-cb`). The loop mixes decode tokens and prefill chunks in one batch each step. No token-budget policy, priorities or preemption like vLLM | `tools/server/server-context.cpp` |
| **Prefix / prompt caching** | Not a radix tree. Slot choice by longest common prefix; old prompt states saved in host RAM (`--cache-ram`, default 8192 MiB); context checkpoints (default 32 per slot) for SWA and recurrent models; `--cache-reuse` shifts matching chunks | `server-slot-sched.cpp`; [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) (checked 2026-11-25) |
| **FlashAttention** | Own kernels per backend (`-fa auto` default). CUDA has tile, vector, WMMA and MMA variants, including Turing tensor-core paths; KV can be quantized (q8_0, q4_0) and attention reads it directly | `ggml/src/ggml-cuda/fattn*.cu`; `GGML_CUDA_FA_QUANTS` in [build.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) (checked 2026-11-25) |
| **Quantized matmul** | Batch 1-ish: MMVQ (quantized GEMV, dot products on int8). Larger batches: MMQ (own int8 tensor-core GEMM) or dequantize + cuBLAS FP16 | `ggml-cuda/mmvq.cu`, `mmq.cu`, `mmq-few.cu`; `GGML_CUDA_FORCE_MMQ` / `FORCE_CUBLAS` |
| **CUDA Graphs** | Captures the per-token GPU work once, then replays it; patches changed kernel parameters in place and calls `cudaGraphExecUpdate` when the graph changes. Graphs are cached per graph key; disabled below Volta | `ggml-cuda/ggml-cuda.cu` (`ggml_cuda_graph_set_enabled`, `cudaStreamBeginCapture`); [NVIDIA blog](https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs) (checked 2026-11-25) |
| **Kernel fusion** | RMSNorm fusion, GEMV + gated activation, top-k MoE routing, fused adds; optional concurrent streams for Q/K/V (`GGML_CUDA_GRAPH_OPT=1`) | `ggml-cuda/ggml-cuda.cu` (`ggml_cuda_try_fuse`); [discussion #17621](https://github.com/ggml-org/llama.cpp/discussions/17621) (checked 2026-11-25) |
| **CPU/GPU hybrid offload** | `-ngl N` layers on GPU; `-ot regex=buffer` places any tensor; `--cpu-moe` / `--n-cpu-moe` keep experts on CPU; big batches pull host weights to GPU (`offload_op`); MoE cache keeps hot experts in VRAM; `--fit on` auto-sizes | `ggml-backend.cpp` (sched), `src/llama-moe-cache.cpp`, `common/arg.cpp` |
| **Speculative decoding** | Many types via `--spec-type`: `draft-simple`, `draft-eagle3`, `draft-mtp`, DFlash variants, and n-gram methods (`ngram-cache`, `ngram-simple`, `ngram-map-k`, `ngram-mod`) | `common/speculative.cpp`; [docs/speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) (checked 2026-11-25) |
| **Multi-GPU** | `-sm layer` (default, pipeline-style), `-sm tensor` (experimental tensor parallel through a "meta" backend, NCCL), `row` deprecated | `ggml/src/ggml-backend-meta.cpp`; [docs/multi-gpu.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md) (checked 2026-11-25) |
| **One CUDA source for AMD** | HIP build compiles `ggml-cuda/*.cu` through `vendors/hip.h`, which renames CUDA calls; AMD tuning headers per GPU family | `ggml/src/ggml-hip/CMakeLists.txt`, `ggml/src/ggml-cuda/vendors/hip.h` |
| **CPU speed** | Hand-written SIMD per ISA, runtime weight "repacking" into interleaved layouts, llamafile tinyBLAS, Intel AMX, Arm KleidiAI, `GGML_CPU_ALL_VARIANTS` picks the ISA at run time | `ggml/src/ggml-cpu/arch/`, `repack.cpp`, `llamafile/sgemm.cpp` |
| **Run-time loadable backends** | Each backend can be a `.so`/`.dll` found and loaded at start-up (`GGML_BACKEND_DL`); interface versioned by `GGML_BACKEND_API_VERSION 3` | `ggml/src/ggml-backend-reg.cpp`, `ggml-backend-dl.cpp`, `ggml-backend-impl.h` |
| **Structured output** | GBNF grammars; JSON schema converted to GBNF; applied in the sampler | `src/llama-grammar.cpp`, `common/json-schema-to-grammar.cpp` |

**The backend interface in one table** (from `ggml-backend-impl.h`; see the earlier teardown for
detail): `reg` (find devices) → `device` (memory, `supports_op`, buffer types) → `buffer_type` /
`buffer` (allocate, set/get tensor) → `backend` (`graph_compute`, async copies, events). There is no
`load_model`: a model is just tensors in buffers.

**A "Q4_K_M" file is a mix of types** (`src/llama-quant.cpp`): mostly Q4_K, with some `attn_v` and
`ffn_down` tensors raised to Q5_K or Q6_K, and `output` in Q6_K. Reading such a file needs all three
kernels.

| Type | Block | Bits/weight | Note |
|---|---|---|---|
| Q8_0 | 32 weights + one f16 scale | 8.5 | Simplest; best first type to implement |
| Q4_0 | 32 weights + one f16 scale | 4.5 | Legacy, fast, lower quality |
| Q4_K | 256 super-block, 8 sub-blocks, 6-bit scales and mins, f16 super-scale | 4.5 | Core of Q4_K_M |
| Q5_K | Q4_K + one high bit | 5.5 | Inside Q4_K_M |
| Q6_K | 256 super-block, 16 sub-blocks, 8-bit scales | 6.5625 | `output` and some FFN tensors |
| IQ1_S-IQ4_XS | Lattice / codebook quants | about 1.6-4.5 | Need an imatrix to be good |
| MXFP4, NVFP4 | 4-bit float microscaling | about 4.25 | gpt-oss and Blackwell-era models |

Bits per weight from code comments in `ggml-common.h` (own reading, earlier teardown).

## 5. Support matrix

| Area | Support (checked 2026-11-25 unless noted) |
|---|---|
| **CPU** | x86 (SSE→AVX-512, AMX), Arm (NEON, SVE, KleidiAI), RISC-V, PowerPC, s390x (+zDNN), LoongArch, WASM. Tier: excellent |
| **NVIDIA** | CUDA; default archs include `75-virtual`, so T4 (sm75) works; FlashAttention and MMQ have Turing tensor-core paths; CUDA graphs need Volta+ ([build.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md); own reading) |
| **AMD** | HIP/ROCm (binaries built against ROCm 10.0), also Vulkan ([releases](https://github.com/ggml-org/llama.cpp/releases)) |
| **Intel** | SYCL (GPU), OpenVINO (CPU/GPU/NPU), Vulkan |
| **Apple** | Metal (first-class; Apple Silicon is a primary target) |
| **Mobile / NPU** | Qualcomm Hexagon NPU and Adreno OpenCL; Huawei Ascend (CANN); Android and iOS builds |
| **Other** | WebGPU, MUSA (Moore Threads), RPC (remote device over network), BLAS (OpenBLAS/BLIS/AOCL) |
| **Model architectures** | 189 graph builders in `src/models/` @2d5b3dd; v1.0 blog says "more than 150 architecture variants". Dense (Llama, Qwen, Mistral, Gemma, Phi), MoE (Mixtral, DeepSeek, Qwen3-MoE, gpt-oss), SSM/hybrid (Mamba, RWKV, Qwen3.5-style), encoders for embeddings/rerank, multimodal via `mtmd`, TTS |
| **Formats** | **GGUF only** at run time. Safetensors/PyTorch converted offline with `convert_hf_to_gguf.py`. LoRA adapters as GGUF |
| **Weight quantization** | F32, F16, BF16, Q4_0/1, Q5_0/1, Q8_0, Q2_K-Q8_K, IQ1_S-IQ4_XS, TQ1_0/TQ2_0 (ternary), MXFP4, NVFP4 (from `enum ggml_type`, earlier teardown) |
| **KV-cache quantization** | `-ctk` / `-ctv`: f16, bf16, q8_0, q4_0, and more; FA kernels compiled by default for `q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16` ([build.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)) |
| **Parallelism** | Pipeline-style layer split (default); experimental tensor split (CUDA + NCCL, FA on, unquantized KV, not all archs); no expert parallelism as a named mode; no disaggregated prefill/decode ([multi-gpu.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md)) |

## 6. API and deployment surface

| Surface | Detail |
|---|---|
| C API | `include/llama.h` (models, contexts, batches, sampling, state save/load) and `ggml/include/*.h`; semver since v1.0.0 |
| Binaries | `llama-server`, `llama-cli`, `llama-bench`, `llama-quantize`, `llama-imatrix`, `llama-perplexity`, `llama-eval-callback`, `llama-gguf-split`, and more |
| OpenAI-compatible HTTP | `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`, `/v1/rerank`; Anthropic-compatible messages endpoint (earlier teardown) |
| Native HTTP | `/completion`, `/tokenize`, `/detokenize`, `/apply-template`, `/embedding`, `/infill`, `/tts`, `/props`, `/lora-adapters`, `/health` (503 while loading), `/metrics` (Prometheus, needs `--metrics`) |
| Key server flags | `-np` (slots, default auto), `-cb` (on), `-kvu` (on when slots auto), `--cache-ram 8192`, `--cache-reuse 0`, `-ctxcp 32`, `-fa auto`, `--fit on`, `--spec-type`, `-md`, `--api-key(-file)`, `--host 127.0.0.1`, `--port 9931` (default is 9931 in `common/common.h` @2d5b3dd, not the old 8080) |
| Router mode | `--models-dir`, `--models-max 4`, `--models-autoload`: one child process per model, loaded on demand |
| Model download | `-hf <repo>:<quant>` pulls a GGUF from the Hugging Face Hub |
| Packaging | Docker images, OS packages, desktop apps; built into Ollama, LM Studio, LocalAI, llamafile and many apps |

Source: [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md),
[HF blog](https://huggingface.co/blog/ggml-org/llama-cpp-v1) (checked 2026-11-25).

## 7. Performance

**Published numbers** (community runs unless marked; not re-run by me):

| Setup | Number | Conditions | Source |
|---|---|---|---|
| Tesla T4, Llama-2-7B Q4_0 | pp512 **1219 t/s** (FA off), **1310 t/s** (FA on); tg128 **46.4 t/s** (FA off), **44.0 t/s** (FA on) | `llama-bench -ngl 99 -fa 0,1`, commit `d32e03f`, single user | [discussion #15013](https://github.com/ggml-org/llama.cpp/discussions/15013) (checked 2026-11-25; community) |
| RTX 3090 / RTX 4090 / A100 / H100, same model | tg128 FA on: 162 / 189 / 201 / 281 t/s; pp512 FA on: 5560 / 14771 / 5286 / 11263 t/s | same command, different commits per row | same (community) |
| Fusion work, Qwen3-30B-A3B Q4_K_M, RTX 4090 | tg128 198 → **271 t/s** | FA on, all layers on GPU | [discussion #17621](https://github.com/ggml-org/llama.cpp/discussions/17621) (maintainer post, Nov 2025; checked 2026-11-25) |
| Fusion work, gpt-oss-20B MXFP4, RTX 5090 | tg128 329 → **419 t/s** (about 80% of the author's bandwidth limit of about 520) | same | same |
| CUDA graphs | up to **1.2x** for a 7B model on H100, batch 1 | Linux, Aug 2024 code | [NVIDIA blog](https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs) (**vendor claim**; checked 2026-11-25) |
| Concurrency vs vLLM, H200, Llama-3.1-8B F16 | at 64 users vLLM had **>35x requests/s** and **>44x output tokens/s**; equal at 1 user; llama.cpp ITL lower and steadier above 4 users | llama.cpp b6100 vs vLLM 0.10.0; `-ngl 99`; `-np` **not stated** (may have limited llama.cpp) | [Red Hat](https://developers.redhat.com/articles/2025/09/30/vllm-or-llamacpp-choosing-right-llm-inference-engine-your-use-case) (checked 2026-11-25; Red Hat backs vLLM, treat as interested party) |

**How to read the T4 row.** Q4_0 7B is about 3.6 GiB. 46 t/s × 3.6 GiB ≈ 166 GiB/s, about 52% of the
T4's 320 GB/s peak (own arithmetic, unverified). That is the bandwidth roofline idea in action, and a
useful target for ULIE's own GEMV kernels.

**Known weaknesses**
- Throughput under many users: one loop thread, slot-based design, no token-budget scheduler or
  preemption, KV pool fixed at start.
- Prefill is weaker than vLLM/TensorRT-LLM on big GPUs (a reader comment on the v1.0 blog says so;
  **unverified**, but MMQ vs cuBLAS/CUTLASS trade-offs make it plausible).
- Some fusions help one GPU and hurt another: a user saw `GGML_CUDA_GRAPH_OPT=1` drop from 61.8 to
  54.8 t/s on a GB10 box ([#17621](https://github.com/ggml-org/llama.cpp/discussions/17621), community).
- A CUDA error aborts the whole process (`GGML_ABORT`); isolation only via router child processes.
- Op coverage differs by backend; a missing op silently falls back to CPU, which can be slow.
- Tensor parallel is experimental and CUDA-only for good speed.

## 8. Strengths, weaknesses, when to choose it

| Strengths | Weaknesses |
|---|---|
| Runs everywhere: widest hardware list of any engine | Not built for high-concurrency serving |
| Quantized models fit small memory; GGUF ecosystem on the Hub | GGUF-only; conversion step for new models |
| One binary, no Python, MIT licence | Many knobs; defaults change often (port, `--fit`, `-np auto`) |
| Hybrid CPU/GPU and MoE offload are best-in-class | Multi-GPU and TP are weaker than vLLM/SGLang/TRT-LLM |
| New models supported fast (community) | Process dies on device error |
| Very readable kernels for learning | ~500k lines in ggml alone; hard to own fully |

| Choose... | When |
|---|---|
| **llama.cpp** | Laptop, Mac, phone, CPU-only server, mixed hardware, 1-4 users, very large MoE on a small GPU, offline/air-gapped single binary |
| **Ollama / LM Studio** | Same as llama.cpp but you want a friendly wrapper and model manager |
| **vLLM / SGLang** | Many users on data-centre GPUs; prefix-heavy or agentic traffic (SGLang) |
| **TensorRT-LLM / Dynamo** | Maximum NVIDIA throughput, FP8/FP4, disaggregated serving at scale |
| **ONNX Runtime GenAI** | Windows/DirectML or NPU apps shipping inside a product |

## 9. What ULIE should take

Maps to [decisions.md](../../../decisions.md) D8-D21, [architecture.md](../../../design-history/architecture.md)
and [recommended-stack.md](../../recommended-stack.md).

**Reuse (as is)**
| Item | How | ULIE decision |
|---|---|---|
| GGUF quant block layouts (Q8_0, Q4_K, Q5_K, Q6_K) | Bit-identical structs, credited (MIT) | D15, ADR-0010 |
| `llama-quantize`, `llama-imatrix`, `convert_hf_to_gguf.py` | Offline tools to make test files; never at run time | D15 |
| llama.cpp itself | Pinned `bNNNNN` build as the CPU and single-user baseline; same GGUF file, record `-np`, `-kvu`, `-fa`, `-ngl` | D20, ADR-0021 |
| ggml reference kernels | Correctness oracle for our dequant/GEMV (bit-exact or stated tolerance) | D10, ADR-0004 |
| Chat-template engine | `common/jinja` is a candidate (MIT) after review | stack section 2 |
| cpp-httplib | Same choice as llama-server | stack section 2 |

**Copy the idea (own code)**
| Idea | ULIE form | Decision |
|---|---|---|
| Backend vtables: reg → device → buffer type → buffer → compute, plus `supports_op` | `Device`/`Buffer`/`Stream` layer + ops registry with `supports()` checked at load | D10, ADR-0005 |
| Single CUDA source for HIP via `vendors/hip.h` | Our `gpu_*` portability header | D12, ADR-0007 |
| Run-time ISA pick (`GGML_CPU_ALL_VARIANTS`) | AVX2 baseline + AVX-512 variant picked at start-up | D13, ADR-0008 |
| CUDA graph capture with in-place parameter patching | Graph per batch-size bucket, replay for decode; patch pointers instead of re-capturing | stack (CUDA graphs); new ADR later |
| Fusions that matter for decode (RMSNorm+mul, GEMV+SiLU-gate, add+norm) | Fuse only where profiling shows memory traffic | D10 |
| `--fit`: size context and offload from free memory | Memory estimator + admission | ADR-0016 |
| Host-RAM prompt cache (`--cache-ram`) | Later second tier for the prefix index | ADR-0016 (Phase 5 CPU tier) |
| n-gram speculative decoding (no draft model) | First speculative method: cheap, CPU-testable, fits the "k tokens per step" seam | stack section 3 |
| `llama-bench` style output (pp/tg ± stddev) | `ulie bench` micro-benchmark format, comparable rows | ADR-0021 |
| `/health` returns 503 while loading | Same in `/ready` | D16 |

**Do differently**
| llama.cpp | ULIE | Why / decision |
|---|---|---|
| Token-granular cell pool, slots, fixed per-slot split when not unified | Paged blocks (start 16), block tables in CSR, ref counts, hash-chain prefix index | ADR-0016; the measured concurrency gap is our portfolio story |
| One loop thread with slot logic | Token-budget step scheduler (vLLM V1 style), policy interface, recompute preemption | D17, ADR-0017 |
| `GGML_ABORT` on CUDA error | Fail fast on sticky errors with clean exit, then worker-process isolation in v1.0 | D17, ADR-0012 |
| Silent CPU fallback for unsupported ops | Fail at load unless `--allow-fallback` | ADR-0005 |
| GGUF-only, own tokenizer | Safetensors first, GGUF as v1 Should; HF tokenizers | D11, D15 |
| Own GEMM for quantized prefill (MMQ) | cuBLAS for float GEMM; own GEMV for decode | D10 |
| ~15 backends | Tier 1 CPU + CUDA, Tier 2 HIP; interface ready for more | D13 |

**Open question to test:** should ULIE add a "ggml adapter" backend later (Option D in the earlier
teardown) to reach Vulkan, Metal and SYCL cheaply? Still unverified; needs a spike after v1.

## 10. Hands-on study plan

All commands target `master` at a pinned build. Write down the build number (`llama-cli --version`)
in every result. Model: Qwen3-0.6B (ULIE's first target, D14). Repo names marked (verify) were not
opened today.

**Exercise 1 - CPU build and thread sweep (local machine, about 30 min)**
```bash
sudo apt-get install -y build-essential cmake git
git clone --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 6
./build/bin/llama-bench -hf Qwen/Qwen3-0.6B-GGUF:Q8_0 -p 512 -n 128 -t 1,2,4,6   # repo (verify)
```
Learn: pp scales with threads (compute-bound); tg stops scaling early (memory-bound). Plot both.

**Exercise 2 - Make and inspect your own GGUF (local CPU, about 45 min)**
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements/requirements-convert_hf_to_gguf.txt huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir qwen3-0.6b
python convert_hf_to_gguf.py qwen3-0.6b --outtype f16 --outfile q06-f16.gguf
for t in Q8_0 Q4_K_M Q2_K; do ./build/bin/llama-quantize q06-f16.gguf q06-$t.gguf $t; done
python gguf-py/gguf/scripts/gguf_dump.py q06-Q4_K_M.gguf | head -80   # see the type mix
ls -l q06-*.gguf
```
Learn: GGUF layout; count Q4_K vs Q5_K vs Q6_K tensors in "Q4_K_M"; file size vs bits per weight.
Then run `llama-perplexity -m q06-<type>.gguf -f <any long text file>` for each type and table size vs perplexity.

**Exercise 3 - T4: offload, FlashAttention and KV quant (Kaggle, GPU T4 x2, about 60 min)**
```bash
nvidia-smi   # record driver; pick the CUDA build that matches
git clone --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 && cmake --build build -j 4
export CUDA_VISIBLE_DEVICES=0
./build/bin/llama-bench -m q06-Q4_K_M.gguf -ngl 0,10,20,99 -fa 0,1 -p 512 -n 128
./build/bin/llama-bench -m q06-Q4_K_M.gguf -ngl 99 -fa 1 -ctk f16,q8_0 -ctv f16,q8_0 -d 0,4096
```
Learn: how tg changes with layers on GPU; FA effect; KV quant effect at depth 4096 (`-d`). Compute
% of the T4's 320 GB/s bandwidth for tg. Compare with the community T4 row in section 7.

**Exercise 4 - Server concurrency (Kaggle T4 or CPU, about 60 min)**
```bash
./build/bin/llama-server -m q06-Q4_K_M.gguf -ngl 99 -np 8 -c 16384 --metrics --port 8080 &
seq 1 32 | xargs -P 8 -I{} curl -s localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write 200 words about rivers. {}"}],"max_tokens":256}' \
  -o /dev/null -w '%{time_total}\n'
curl -s localhost:8080/metrics | grep -E 'tokens|requests'
```
Repeat with `-P 1`, `-P 8`, `-P 32` and with `-np 1`. Learn: where throughput flattens; how slots
and `-np` change it. Keep this script: it is ULIE's first load test baseline (D20).

**Exercise 5 - Trace one forward pass (CPU, about 30 min)**
```bash
./build/bin/llama-eval-callback -m q06-Q8_0.gguf -p "Hello" -n 1 --no-warmup 2>&1 | head -150
```
Learn: the exact op sequence for one Qwen3 layer (norm, Q/K/V matmuls, RoPE, attention, SwiGLU).
Write it down: it is the op list ULIE's registry must cover for Qwen3-0.6B. Then open
`src/models/qwen3.cpp` and match each op to a line.

## 11. Quiz

1. What are the three layers of llama.cpp, and which one would ULIE's backend layer resemble?
2. Why does a "Q4_K_M" file need Q5_K and Q6_K kernels as well?
3. How is llama.cpp's KV cache different from vLLM's PagedAttention?
4. What does `-ngl 20` do, and why does prefill sometimes still use the GPU for CPU-resident layers?
5. Why can token generation get faster when weights are quantized, even with no change to compute?
6. Name two reasons llama.cpp's throughput stays flat under many users, and the ULIE decision that targets each.

<details>
<summary>Answers</summary>

1. `ggml` (tensors, ops, backends, scheduler), `libllama` (GGUF loading, model graphs, KV cache,
   sampling) and the apps (`llama-server`, `llama-cli`). ULIE's Device layer + ops registry copies
   the shape of ggml's backend interface (ADR-0005).
2. The Q4_K_M recipe in `llama-quant.cpp` raises some `attn_v` and `ffn_down` tensors to Q5_K/Q6_K
   and stores `output` in Q6_K, so one file mixes three types.
3. llama.cpp keeps a pool of cells, one per token position, each with a bitset of sequences that use
   it; attention uses masks or row lists. vLLM uses fixed-size blocks (e.g. 16 tokens) and per-request
   block tables. llama.cpp's is like paging with a page size of one token.
4. It keeps 20 layers' weights in VRAM and runs them on the GPU; the rest run on the CPU. For large
   batches (prefill) the scheduler's `offload_op` copies host weights to the GPU because prefill is
   compute-bound and the copy pays off.
5. Decode reads every weight once per token, so it is limited by memory bandwidth. Fewer bytes per
   weight means fewer bytes to read per token.
6. One loop thread does all slot work and post-processing (ULIE: one engine thread for scheduling
   only, front end separate, D17); no token-budget scheduler or preemption and a fixed slot/cell
   design (ULIE: token-budget step scheduler ADR-0017 and paged KV with prefix index ADR-0016).
</details>

## 12. Sources
All checked 2026-11-25.

| # | Source | Used for |
|---|---|---|
| 1 | [ggml-org/llama.cpp repo](https://github.com/ggml-org/llama.cpp) | Licence, stars, activity |
| 2 | [Releases page](https://github.com/ggml-org/llama.cpp/releases) | b12728, binary matrix |
| 3 | [HF blog: llama.cpp v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) | Version, semver promise, distribution |
| 4 | Source @[`2d5b3dd`](https://github.com/ggml-org/llama.cpp/tree/2d5b3ddde360cbcefc641cc46cd9e00d700f277a) (own shallow clone) | File pointers, version 1.1.0, port 9931, CUDA graph logic, slot scheduler |
| 5 | [tools/server/README.md](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) | Endpoints, flags, defaults |
| 6 | [docs/build.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) | CUDA options, env vars |
| 7 | [docs/multi-gpu.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md) | Split modes, NCCL, caveats |
| 8 | [docs/speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) | Speculative types |
| 9 | [GGUF spec](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) | File format |
| 10 | [Discussion #15013: CUDA scoreboard](https://github.com/ggml-org/llama.cpp/discussions/15013) | T4 and other GPU numbers (community) |
| 11 | [Discussion #17621: CUDA token generation](https://github.com/ggml-org/llama.cpp/discussions/17621) | Fusion, streams, numbers |
| 12 | [NVIDIA blog: CUDA graphs in llama.cpp](https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs) | Graph mechanism, 1.2x (vendor claim) |
| 13 | [Red Hat: vLLM or llama.cpp](https://developers.redhat.com/articles/2025/09/30/vllm-or-llamacpp-choosing-right-llm-inference-engine-your-use-case) | Concurrency comparison |
| 14 | [Simon Willison: ggml.ai joins Hugging Face](https://simonwillison.net/2026/Feb/20/ggmlai-joins-hugging-face/) | Governance (secondary) |
| 15 | [Earlier teardown](../../engines/llama-cpp.md) | Backend interface, KV design, quant table, R-item evidence |

**Unverified in this note:** HF repo names in exercises marked (verify); the prefill-weakness comment; governance details; bandwidth-% arithmetic; whether the old
batch-size-1 limit on CUDA graphs is fully gone (code @2d5b3dd caches graphs per key and only
disables them below Volta, own reading).
