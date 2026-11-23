# Requirements: tinyserve

**Status:** draft 1, 23 Nov 2026. Requirements phase; no code yet.

Each requirement has an ID so code, tests and commits can point to it. The priority column:
- **Must:** needed for v1.0.
- **Should:** wanted for v1.0, may slip.
- **Later:** after v1.0.

## 1. Goal
Build an optimised LLM inference engine from scratch:
- It serves large language models over an HTTP API to many users at once.
- It runs on **NVIDIA and AMD GPUs** with **its own GPU kernels**.
- It has a correct (slower) fallback on any other device.

It is a learning and portfolio project. Every feature is built, tested, measured and written up. Success means:
1. Correct output, checked against Hugging Face.
2. Honest numbers, compared with vLLM on the same GPU and the same model.
3. Clear write-ups.

It is **not** trying to replace vLLM, SGLang or TensorRT-LLM.

## 2. Users and use
| Who | What they do |
|---|---|
| Developer (the owner) | Runs the engine on a rented or free cloud GPU, benchmarks it, reads profiles |
| API client | Sends OpenAI-style requests, gets streamed tokens |
| Reader / reviewer | Clones the repo, runs the tests on CPU, runs one benchmark on their GPU |

## 3. Functional requirements

### 3.1 Models
| ID | Requirement | Priority |
|---|---|---|
| FR-M1 | Load GPT-2 (124M–355M) from Hugging Face safetensors into the engine's own model code (no `transformers` model classes at run time) | Must |
| FR-M2 | Load the Llama family layout (RoPE, RMSNorm, SwiGLU, GQA): Qwen2.5 0.5B / 1.5B / 7B and Llama 3.x 1B / 3B / 8B | Must |
| FR-M3 | Read the model shape from the model's `config.json`, so new sizes need no code change | Must |
| FR-M4 | Tokenizer from the model's `tokenizer.json` (Hugging Face `tokenizers` library); chat template from `tokenizer_config.json` | Must |
| FR-M5 | Mixture-of-experts layout (Qwen MoE / Mixtral style) | Later |

### 3.2 API and server
| ID | Requirement | Priority |
|---|---|---|
| FR-A1 | OpenAI-compatible `POST /v1/completions` and `POST /v1/chat/completions` | Must |
| FR-A2 | Streaming with server-sent events (`stream: true`), first token sent as soon as it exists | Must |
| FR-A3 | `GET /v1/models`, `GET /health`, `GET /metrics` (Prometheus format) | Must |
| FR-A4 | Request options: `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `n=1` | Must |
| FR-A5 | Cancel a request when the client disconnects, and free its memory | Must |
| FR-A6 | Offline Python API (`LLM.generate(prompts, params)`) for benchmarks and tests | Must |
| FR-A7 | Reject requests that cannot fit (prompt longer than the context) with a clear 400 error | Must |
| FR-A8 | Structured output (JSON schema / grammar) | Later |

### 3.3 Scheduling and batching
| ID | Requirement | Priority |
|---|---|---|
| FR-S1 | **Continuous batching:** requests join and leave the running batch at every step | Must |
| FR-S2 | Separate prefill (reading the prompt) and decode (writing tokens) phases in one scheduler | Must |
| FR-S3 | **Chunked prefill:** split long prompts so they don't block decoding for other users | Must |
| FR-S4 | **Preemption:** when KV memory runs out, pause the newest requests and resume them later (recompute first; swap to CPU memory as Should) | Must |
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

### 3.5 Kernels (the core of the project)
Every custom kernel has a **plain PyTorch reference version**:
- It is the correctness oracle in tests.
- It is the fallback on devices without kernel support.

| ID | Requirement | Priority |
|---|---|---|
| FR-G1 | Own **paged-attention decode kernel** in Triton (reads K/V through the block table) | Must |
| FR-G2 | Own **prefill attention kernel** in Triton, FlashAttention style (tiles, online softmax, causal mask) | Must |
| FR-G3 | **Fused int8 dequantize inside attention** (no separate dequantize pass) | Must |
| FR-G4 | Fused RMSNorm and fused RoPE kernels | Should |
| FR-G5 | Fused SwiGLU / activation kernel | Should |
| FR-G6 | Sampling on the GPU (top-k / top-p without copying logits to CPU) | Should |
| FR-G7 | Weight-only int8 / int4 matmul kernel | Later |
| FR-G8 | One hand-written CUDA (and matching HIP) kernel, to show the low-level path next to Triton | Later |

### 3.6 Execution
| ID | Requirement | Priority |
|---|---|---|
| FR-E1 | **GPU graphs** for decode steps (CUDA graphs on NVIDIA, HIP graphs on AMD through the same PyTorch API), captured for a set of batch sizes | Must |
| FR-E2 | fp16 everywhere; bf16 where the GPU supports it; selected automatically | Must |
| FR-E3 | Single GPU | Must |
| FR-E4 | Tensor parallelism over 2+ GPUs (NCCL on NVIDIA, RCCL on AMD) | Later |
| FR-E5 | Speculative decoding (small draft model) | Later |

### 3.7 Observability
| ID | Requirement | Priority |
|---|---|---|
| FR-O1 | Metrics per request: time to first token (TTFT), time between tokens (ITL), total time, tokens in/out | Must |
| FR-O2 | Engine metrics: running/waiting requests, KV blocks used, prefix hit rate, step time split (prefill/decode) | Must |
| FR-O3 | Structured JSON logs | Must |
| FR-O4 | A profile mode that records a PyTorch profiler trace for N steps | Must |

## 4. Non-functional requirements

### 4.1 Correctness
| ID | Requirement |
|---|---|
| NFR-C1 | For every supported model, logits match Hugging Face `transformers` within a stated tolerance (fp32: 1e-4; fp16/bf16: stated per model, about 1e-2) |
| NFR-C2 | Greedy decoding gives **identical tokens** with and without each optimisation that should not change output (batching, paging, prefix cache, graphs, chunked prefill) |
| NFR-C3 | Each kernel matches its PyTorch reference over a grid of shapes (batch, heads, head size, block size, length), including odd lengths and empty or full blocks |
| NFR-C4 | Quality-changing features (int8/FP8 KV, weight quantisation) report the change: perplexity on WikiText-2 and % identical greedy tokens |

### 4.2 Performance (targets, measured on the same GPU and model as vLLM)
| ID | Target at v1.0 |
|---|---|
| NFR-P1 | Output tokens/s at 64 concurrent users: **at least 50% of vLLM's** on the same GPU and model; the gap explained from profiles |
| NFR-P2 | Single-user decode speed: at least 70% of the GPU's memory-bandwidth limit (bytes of weights + KV read per token ÷ bandwidth), shown on a roofline chart |
| NFR-P3 | Continuous batching gives at least 3× the throughput of one-at-a-time at 32 users |
| NFR-P4 | Prefix cache: TTFT with a cached 1,000-token system prompt at most 20% of the uncached TTFT |
| NFR-P5 | Paged KV wastes less than 5% of reserved KV memory (against an estimate for a contiguous per-request allocation) |

These are targets. If one is missed, the README says so and explains why. Numbers are never adjusted to fit.

### 4.3 Measurement rules
- Same protocol every time ([benchmarking.md](benchmarking.md)): warm-up, 3 runs, median and min–max.
- Record the full environment: GPU, driver, CUDA/ROCm, PyTorch, Triton, engine commit.
- vLLM is run on the same machine with comparable settings.

### 4.4 Portability
See [platform-support.md](platform-support.md) for the full matrix and tiers. In short:
| ID | Requirement |
|---|---|
| NFR-X1 | **Linux x86-64 with NVIDIA (CUDA) and AMD (ROCm):** full engine with own kernels (Tier 1) |
| NFR-X2 | **Linux ARM64 with NVIDIA** (Grace Hopper, Jetson Orin): full engine (Tier 2) |
| NFR-X3 | **Windows x86-64 with NVIDIA:** through WSL2 as Tier 1; natively as Tier 2 |
| NFR-X4 | **Windows with AMD, and any other device** (CPU x86/ARM, Apple Silicon MPS, Intel XPU): reference path, correct but not optimised (Tier 3) |
| NFR-X5 | No vendor-specific code outside `tinyserve/backends/`. The scheduler, cache manager, models and API never import CUDA- or ROCm-only modules |
| NFR-X6 | Backend picked automatically at start (detect device and features), overridable by a setting |

### 4.5 Software versions
| Item | Supported |
|---|---|
| Python | 3.10, 3.11, 3.12, 3.13 |
| PyTorch | 2.5 or newer (one pinned version per release, tested) |
| Triton | the version paired with that PyTorch |
| NVIDIA | CUDA 12.x driver stack; GPUs from Turing (compute capability 7.5, e.g. T4) upward |
| AMD | ROCm 6.2 or newer; CDNA (MI200, MI300) and RDNA3 (RX 7900) |

### 4.6 Quality of the code
| ID | Requirement |
|---|---|
| NFR-Q1 | Unit tests run on CPU alone (reference path), so anyone can run them and CI runs them for free |
| NFR-Q2 | GPU tests are marked, run by hand on cloud GPUs, and their results saved under `results/` with the environment |
| NFR-Q3 | Type hints and docstrings on public functions; `ruff` for lint and format |
| NFR-Q4 | One commit per build step with a detailed message |
| NFR-Q5 | Every version's README section records problems hit, decisions and trade-offs, and what didn't work |

### 4.7 Packaging
| ID | Requirement | Priority |
|---|---|---|
| NFR-D1 | `pip install -e .` from the repo; optional extras `[cuda]`, `[rocm]` | Must |
| NFR-D2 | One command to start the server: `tinyserve serve <model>` | Must |
| NFR-D3 | Docker images for CUDA and ROCm | Should |
| NFR-D4 | Published wheels | Later |

### 4.8 Security and licences
- The server binds to localhost by default; an API key option is available.
- Request size limits are enforced.
- Only open model weights with licences that allow this use are used.
- Third-party code ideas are credited (vLLM, FlashAttention, Triton tutorials, nano-vllm). Nothing is copied without its licence.

## 5. Out of scope for v1.0
- Training or fine-tuning.
- Multi-node serving.
- Vision or audio models.
- A web UI.
- Production hardening beyond the security basics above.
- Matching vLLM's model coverage.

## 6. Open questions
| # | Question | Default until answered |
|---|---|---|
| Q1 | Which GPU is the main development GPU? | Free Kaggle/Colab T4 for building; rented L4 / RTX 4090 for final numbers |
| Q2 | Which AMD GPU for Tier 1 testing? | Rent hourly (AMD Developer Cloud or a GPU cloud with MI300X / RX 7900) |
| Q3 | First large model for headline numbers | Qwen2.5-1.5B-Instruct (fits a 16 GB T4 in fp16 with room for KV) |
| Q4 | Who tests native Windows? | Best effort; Windows results come from a rented Windows GPU VM, or are marked untested |
