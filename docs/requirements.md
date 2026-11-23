# Requirements: tinyserve

> **23 Nov 2026: draft, under review.** Phase 0 research ([research/](research/README.md)) will produce the
> end-to-end PRD ([prd/](prd/README.md)); this file is rewritten from it. Open conflicts with the
> owner's research brief are listed in research/README.md ("Decisions to re-examine").

**Status:** draft 2, 23 Nov 2026. Language changed to C++ (see [decisions.md](decisions.md), D6).
Requirements phase; no code yet.

Each requirement has an ID so code, tests and commits can point to it. The priority column:
- **Must:** needed for v1.0.
- **Should:** wanted for v1.0, may slip.
- **Later:** after v1.0.

## 1. Goal
Build an optimised LLM inference engine from scratch **in C++**:
- It serves large language models over an HTTP API to many users at once.
- It runs on **NVIDIA GPUs (CUDA) and AMD GPUs (HIP/ROCm)** with **its own GPU kernels written once and compiled for both**.
- It has a correct (slower) CPU path on any machine.

The engine is **one native binary with no Python at run time**. Python is used only in `tools/` to create reference outputs from Hugging Face for the tests.

It is a learning and portfolio project. Every feature is built, tested, measured and written up. Success means:
1. Correct output, checked against Hugging Face.
2. Honest numbers, compared with vLLM and llama.cpp on the same GPU and the same model.
3. Clear write-ups.

It is **not** trying to replace vLLM, SGLang, TensorRT-LLM or llama.cpp.

## 2. Users and use
| Who | What they do |
|---|---|
| Developer (the owner) | Builds and runs the engine on a rented or free cloud GPU, benchmarks it, reads profiles |
| API client | Sends OpenAI-style requests, gets streamed tokens |
| Reader / reviewer | Clones the repo, builds it, runs the CPU tests, runs one benchmark on their GPU |

## 3. Functional requirements

### 3.1 Models and loading
| ID | Requirement | Priority |
|---|---|---|
| FR-M1 | GPT-2 (124M–355M) with the engine's own layer code | Must |
| FR-M2 | Llama family layout (RoPE, RMSNorm, SwiGLU, GQA): Qwen2.5 0.5B / 1.5B / 7B, Llama 3.x 1B / 3B / 8B | Must |
| FR-M3 | Own **safetensors** reader: parse the header (JSON), memory-map the file, copy tensors to the device. Sharded models (`model.safetensors.index.json`) | Must |
| FR-M4 | Model shape read from `config.json`, so new sizes need no code change | Must |
| FR-M5 | Own **byte-level BPE tokenizer** that reads `tokenizer.json` (GPT-2, Qwen2.5, Llama 3 vocabularies); gives exactly the same token ids as Hugging Face `tokenizers` on a test corpus | Must |
| FR-M6 | Chat formatting: built-in templates for the supported families (ChatML for Qwen, Llama 3 format) | Must |
| FR-M7 | General Jinja chat templates (with a small C++ Jinja library such as minja) | Later |
| FR-M8 | Mixture-of-experts layout (Qwen MoE / Mixtral style) | Later |

### 3.2 API and server
| ID | Requirement | Priority |
|---|---|---|
| FR-A1 | OpenAI-compatible `POST /v1/completions` and `POST /v1/chat/completions` | Must |
| FR-A2 | Streaming with server-sent events (`stream: true`), first token sent as soon as it exists | Must |
| FR-A3 | `GET /v1/models`, `GET /health`, `GET /metrics` (Prometheus text format) | Must |
| FR-A4 | Request options: `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `n=1` | Must |
| FR-A5 | Cancel a request when the client disconnects, and free its memory | Must |
| FR-A6 | Offline command for benchmarks and tests: `tinyserve generate --model ... --prompts file` | Must |
| FR-A7 | Reject requests that cannot fit (prompt longer than the context) with a clear 400 error | Must |
| FR-A8 | Structured output (JSON schema / grammar) | Later |
| FR-A9 | C API (`tinyserve.h`) so other languages (Python, Rust, Go) can embed the engine | Later |

### 3.3 Scheduling and batching
| ID | Requirement | Priority |
|---|---|---|
| FR-S1 | **Continuous batching:** requests join and leave the running batch at every step | Must |
| FR-S2 | Separate prefill (reading the prompt) and decode (writing tokens) phases in one scheduler | Must |
| FR-S3 | **Chunked prefill:** split long prompts so they don't block decoding for other users | Must |
| FR-S4 | **Preemption:** when KV memory runs out, pause the newest requests and resume them later (recompute first; swap to host memory as Should) | Must |
| FR-S5 | Limits: max running requests, max tokens per step, waiting queue length | Must |
| FR-S6 | First-come-first-served by default; priority option | Should |

### 3.4 KV cache and memory
| ID | Requirement | Priority |
|---|---|---|
| FR-K1 | **Paged KV cache:** fixed-size blocks, a block table per request, no large contiguous allocation per request | Must |
| FR-K2 | Size the block pool from free GPU memory after loading weights (a `gpu_memory_fraction` setting) | Must |
| FR-K3 | **Prefix caching:** blocks identified by a hash of their tokens and everything before them; shared between requests; reference-counted; least-recently-used ones freed first | Must |
| FR-K4 | **int8 KV cache** with scales (keys per channel, values per token, as in KIVI), turned on by a setting | Must |
| FR-K5 | FP8 KV cache on GPUs that support FP8 (see platform-support.md) | Should |
| FR-K6 | Report KV usage: blocks used/free, prefix-cache hit rate | Must |
| FR-K7 | Own GPU memory pool (one big allocation, carved up by the engine), no allocation inside the decode loop | Must |

### 3.5 Kernels (the core of the project)
Kernels are written in **CUDA C++** and compiled for AMD with **HIP** from the **same source** through a small portability header (`gpu_compat.h`: maps `cuda*` to `hip*`, warp size 32 vs AMD wavefront 64, intrinsics).

Every kernel has a **plain C++ CPU reference version**:
- It is the correctness oracle in tests.
- It is the CPU path.

| ID | Requirement | Priority |
|---|---|---|
| FR-G1 | Own **paged-attention decode kernel** (reads K/V through the block table) | Must |
| FR-G2 | Own **prefill attention kernel**, FlashAttention style (tiles in shared memory, online softmax, causal mask) | Must |
| FR-G3 | **Fused int8 dequantise inside attention** (no separate dequantise pass) | Must |
| FR-G4 | Own RMSNorm / LayerNorm, RoPE, SwiGLU / GELU, residual-add kernels; fused where it helps | Must |
| FR-G5 | Own embedding lookup, softmax and **sampling on the GPU** (top-k / top-p without copying logits to the host) | Must |
| FR-G6 | Matrix multiplies through vendor libraries (**cuBLAS / cuBLASLt** on NVIDIA, **hipBLAS / hipBLASLt** on AMD) behind one interface | Must |
| FR-G7 | Own GEMM kernel (tiled, shared memory, tensor cores / matrix cores) to learn how it works, compared against cuBLAS/hipBLAS | Should |
| FR-G8 | Weight-only int8 / int4 matmul kernel | Later |

### 3.6 Execution
| ID | Requirement | Priority |
|---|---|---|
| FR-E1 | **GPU graphs** for decode steps (CUDA graphs on NVIDIA, HIP graphs on AMD), captured for a set of batch sizes | Must |
| FR-E2 | fp16 everywhere; bf16 where the GPU supports it; selected automatically | Must |
| FR-E3 | Single GPU; work queued on GPU streams; host and GPU overlap (the next step is scheduled while the GPU runs the current one) | Must |
| FR-E4 | Tensor parallelism over 2+ GPUs (NCCL on NVIDIA, RCCL on AMD) | Later |
| FR-E5 | Speculative decoding (small draft model) | Later |
| FR-E6 | Apple GPU (Metal) backend | Later |

### 3.7 Observability
| ID | Requirement | Priority |
|---|---|---|
| FR-O1 | Metrics per request: time to first token (TTFT), time between tokens (ITL), total time, tokens in/out | Must |
| FR-O2 | Engine metrics: running/waiting requests, KV blocks used, prefix hit rate, step time split (prefill/decode) | Must |
| FR-O3 | Structured JSON logs | Must |
| FR-O4 | Profiling markers (NVTX on NVIDIA, roctx on AMD) so Nsight Systems / rocprof show each engine phase | Must |

## 4. Non-functional requirements

### 4.1 Correctness
| ID | Requirement |
|---|---|
| NFR-C1 | For every supported model, logits match Hugging Face `transformers` within a stated tolerance (fp32 CPU path: 1e-4; fp16/bf16 GPU: stated per model, about 1e-2). Reference logits are made by `tools/make_reference.py` and stored as test fixtures |
| NFR-C2 | Greedy decoding gives **identical tokens** with and without each optimisation that should not change output (batching, paging, prefix cache, graphs, chunked prefill) |
| NFR-C3 | Each GPU kernel matches its CPU reference over a grid of shapes (batch, heads, head size, block size, length), including odd lengths and empty or full blocks |
| NFR-C4 | Quality-changing features (int8/FP8 KV, weight quantisation) report the change: perplexity on WikiText-2 and % identical greedy tokens |
| NFR-C5 | Tokenizer: identical ids to Hugging Face on a fixed multilingual test corpus (English, Hindi, Tamil, code, emoji) |
| NFR-C6 | Memory safety: tests pass under AddressSanitizer / UndefinedBehaviorSanitizer (CPU) and `compute-sanitizer` (NVIDIA) |

### 4.2 Performance (targets, measured on the same GPU and model as vLLM)
| ID | Target at v1.0 |
|---|---|
| NFR-P1 | Output tokens/s at 64 concurrent users: **at least 50% of vLLM's** on the same GPU and model; the gap explained from profiles |
| NFR-P2 | Single-user decode speed: at least 70% of the GPU's memory-bandwidth limit (bytes of weights + KV read per token ÷ bandwidth), shown on a roofline chart |
| NFR-P3 | Continuous batching gives at least 3× the throughput of one-at-a-time at 32 users |
| NFR-P4 | Prefix cache: TTFT with a cached 1,000-token system prompt at most 20% of the uncached TTFT |
| NFR-P5 | Paged KV wastes less than 5% of reserved KV memory (against an estimate for a contiguous per-request allocation) |
| NFR-P6 | Start-up (load a 1.5B model to the GPU) under 10 s from a local disk |

These are targets. If one is missed, the README says so and explains why. Numbers are never adjusted to fit.

### 4.3 Measurement rules
- Same protocol every time ([benchmarking.md](benchmarking.md)): warm-up, 3 runs, median and min–max.
- Record the full environment: GPU, driver, CUDA/ROCm, compiler, engine commit.
- vLLM and llama.cpp are run on the same machine with comparable settings.

### 4.4 Portability
See [platform-support.md](platform-support.md) for the full matrix and tiers. In short:
| ID | Requirement |
|---|---|
| NFR-X1 | **Linux x86-64 with NVIDIA (CUDA) and AMD (ROCm/HIP):** full engine with own kernels (Tier 1) |
| NFR-X2 | **Windows x86-64 with NVIDIA (CUDA, native MSVC build):** full engine (Tier 1 build, Tier 2 GPU testing) |
| NFR-X3 | **Windows x86-64 with AMD (HIP SDK for Windows):** full engine (Tier 2) |
| NFR-X4 | **Linux ARM64 with NVIDIA** (Grace Hopper, Jetson Orin): full engine (Tier 2) |
| NFR-X5 | **CPU path on Linux, Windows and macOS, x86-64 and ARM64:** correct, not optimised (Tier 3) |
| NFR-X6 | No vendor-specific code outside `src/backends/`. Scheduler, cache manager, models, tokenizer and server never include CUDA or HIP headers |
| NFR-X7 | Backend chosen at build time (CMake options `TS_CUDA`, `TS_HIP`; the CPU path is always built) and the device picked at start-up, overridable by a flag |

### 4.5 Toolchain versions
| Item | Supported |
|---|---|
| C++ standard | C++20 for host code; kernels kept to what both nvcc and hipcc accept |
| Build | CMake 3.24 or newer, with presets (`cmake --preset cuda-release`, `hip-release`, `cpu-debug`...) |
| Linux compilers | GCC 11+ or Clang 15+ |
| Windows compiler | MSVC 2022 (Visual Studio 17) |
| macOS compiler | Apple Clang (CPU path only) |
| NVIDIA | CUDA Toolkit 12.x; GPUs from Turing (compute capability 7.5, e.g. T4) upward |
| AMD | ROCm 6.2 or newer on Linux; HIP SDK on Windows; CDNA (MI200, MI300) and RDNA3 (RX 7900) |
| Python (tools only) | 3.10+, for making reference outputs and charts; never needed to run the engine |

### 4.6 Dependencies (kept small, proven libraries only)
| Need | Library |
|---|---|
| HTTP server + SSE streaming | cpp-httplib (header-only) |
| JSON | nlohmann/json |
| Tests | GoogleTest |
| Command line | CLI11 |
| Logging | spdlog |
| Matrix multiplies | cuBLAS / cuBLASLt, hipBLAS / hipBLASLt |
| Fetching dependencies | CMake `FetchContent` (pinned versions) |

Not written by hand unless it's the learning goal: HTTP parsing, JSON parsing. Written by hand
because they are the learning goal: tokenizer, safetensors reader, kernels, scheduler, block
manager, memory pool.

### 4.7 Quality of the code
| ID | Requirement |
|---|---|
| NFR-Q1 | CPU tests run without a GPU, so anyone can run them and CI runs them for free |
| NFR-Q2 | GPU tests are labelled (CTest labels `gpu`, `cuda`, `hip`), run by hand on cloud GPUs, and their results saved under `results/` with the environment |
| NFR-Q3 | `clang-format` and `clang-tidy` configs; warnings as errors in CI |
| NFR-Q4 | RAII for every GPU resource (memory, streams, events, graphs, library handles); no raw `cudaMalloc` outside the memory pool |
| NFR-Q5 | One commit per build step with a detailed message |
| NFR-Q6 | Every version's write-up records problems hit, decisions and trade-offs, and what didn't work |

### 4.8 Packaging
| ID | Requirement | Priority |
|---|---|---|
| NFR-D1 | Build from source with one command per platform (CMake presets) | Must |
| NFR-D2 | One binary: `tinyserve serve --model <path>` | Must |
| NFR-D3 | Docker images for CUDA and ROCm | Should |
| NFR-D4 | Prebuilt release binaries for Linux and Windows | Later |

### 4.9 Security and licences
- The server binds to localhost by default; an API key option is available.
- Request size limits are enforced.
- Untrusted input (JSON, model files) is bounds-checked: the safetensors header and tokenizer file are validated before use.
- Only open model weights with licences that allow this use are used.
- Third-party code ideas are credited (vLLM, FlashAttention, llama.cpp, nano-vllm). Nothing is copied without its licence.

## 5. Out of scope for v1.0
- Training or fine-tuning.
- Multi-node serving.
- Vision or audio models.
- A web UI.
- GGUF files.
- Production hardening beyond the security basics above.
- Matching vLLM's model coverage.

## 6. Open questions
| # | Question | Default until answered |
|---|---|---|
| Q1 | Which GPU is the main development GPU? | Rented GPU with SSH (L4 / RTX 4090 / A10) for building and numbers; Kaggle/Colab T4 for quick checks (compiling CUDA there works but is clumsy) |
| Q2 | Which AMD GPU for Tier 1 testing? | Rent hourly (AMD Developer Cloud or a GPU cloud with MI300X / RX 7900) |
| Q3 | First large model for headline numbers | Qwen2.5-1.5B-Instruct (fits a 16 GB GPU in fp16 with room for KV) |
| Q4 | Who tests Windows GPU builds? | CI compiles them on every push; GPU runs on a rented Windows GPU VM at releases, or marked untested |
| Q5 | His C++ experience | Unknown. Teach modern C++ basics (RAII, move semantics, templates kept light) inside v0.1 |
