# Architecture (planned)

> **23 Nov 2026: draft, under review.** Phase 0 research ([research/](research/README.md)) will produce the
> end-to-end PRD ([prd/](prd/README.md)); this file is rewritten from it. Open conflicts with the
> owner's research brief are listed in research/README.md ("Decisions to re-examine").

High-level design for v1.0, in C++. It will change as the build teaches us things; changes are
recorded in [decisions.md](decisions.md).

## The request path
```
client ──HTTP/SSE──▶ HTTP server ──▶ request queue ──▶ scheduler ──▶ model runner ──▶ backend kernels
   ▲                (server threads)                    │  ▲             │            (CUDA / HIP / CPU)
   └──────── streamed tokens ◀── detokenizer ◀──────── sampler ◀─────────┘
                                                        │
                                          block manager (paged KV, prefix cache)
```
- **Server threads** (cpp-httplib) parse requests, tokenize, and put them on a thread-safe queue.
  They then wait on a per-request token channel and stream server-sent events (SSE) out.
- **One engine thread** owns the GPU. It runs the loop: schedule → build batch → launch the step
  (or replay a graph) → sample on the GPU → copy the chosen token ids back → push them to each
  request's channel → repeat. While the GPU works, the host prepares the next step.

## Parts
| Part | Folder (planned) | Job |
|---|---|---|
| Core | `src/core/` | Tensor view (shape, strides, dtype, device pointer), dtypes (fp32/fp16/bf16/int8), errors, logging |
| Memory | `src/memory/` | GPU memory pool, pinned host buffers, RAII handles |
| Loader | `src/loader/` | safetensors reader (mmap), `config.json` reader, weight placement on the device |
| Tokenizer | `src/tokenizer/` | Byte-level BPE from `tokenizer.json`, chat templates |
| Models | `src/models/` | GPT-2 and Llama-family layers built from kernels |
| Kernels | `src/kernels/` | `.cu` kernels compiled with nvcc (CUDA) or hipcc (HIP) via `gpu_compat.h`; `cpu/` reference twins |
| Backends | `src/backends/` | `cuda`, `hip`, `cpu`: device setup, streams, graphs, GEMM library wrappers. **Only place vendor headers appear** |
| Cache | `src/cache/` | Block pool, block tables, prefix hashes, reference counts, LRU freeing |
| Engine | `src/engine/` | Scheduler (continuous batching, chunked prefill, preemption), engine loop, sampler settings |
| Runner | `src/runner/` | Builds batch metadata, runs the model, captures and replays GPU graphs |
| Server | `src/server/` | OpenAI-style endpoints, SSE, cancellation, metrics |
| App | `src/app/` | `tinyserve` binary: `serve`, `generate`, `bench` sub-commands |
| Tests | `tests/` | GoogleTest; fixtures from `tools/make_reference.py` |
| Tools | `tools/` | Python only: reference logits/tokens from Hugging Face, charts |
| Benchmarks | `bench/` | Load generator, kernel micro-benchmarks, vLLM / llama.cpp comparison scripts |
| Results | `results/<version>/` | Raw numbers + `environment.json` for every published claim |

## Key design choices (first draft)
1. **All C++, one binary.** No Python at run time. One language from the HTTP socket down to the kernels (D6).
2. **One kernel source for NVIDIA and AMD** through `gpu_compat.h`, the same approach llama.cpp uses for its CUDA/HIP backend.
3. **Vendor libraries only for matrix multiplies** (cuBLAS / hipBLAS). Everything that is LLM-serving-specific is written by hand: attention, norms, RoPE, sampling, KV handling. An own GEMM comes later to learn how it works.
4. **One engine thread owns the GPU.** No locks around GPU work; server threads talk to it only through queues.
5. **No allocation in the hot loop.** All GPU memory comes from the pool sized at start-up; batch metadata buffers are preallocated for the largest batch.
6. **The block size is a setting** (default 16 tokens, vLLM's default), so its effect can be measured.
7. **Every kernel has a CPU twin.** Tests compare them, and the CPU path is the Tier 3 engine.

## Prior work to study (credit in every write-up)
| Source | What to learn from it |
|---|---|
| vLLM paper (Kwon et al. 2023, PagedAttention) | Block tables, memory waste numbers, preemption |
| Orca (Yu et al. 2022) | Iteration-level scheduling (continuous batching) |
| FlashAttention 1/2 (Dao et al.) | Tiled attention, online softmax |
| SGLang (Zheng et al. 2023, RadixAttention) | Prefix sharing |
| Sarathi-Serve (Agrawal et al. 2024) | Chunked prefill, stall-free scheduling |
| KIVI (Liu et al. 2024) | int8/2-bit KV quantisation, per-channel keys |
| llama.cpp (ggml CUDA/HIP backend) | One kernel source for NVIDIA and AMD; portable C/C++ build |
| Karpathy's llm.c | GPT-2 in plain C/CUDA: kernels written step by step |
| TensorRT-LLM, nano-vllm | How a production C++ engine and a small Python engine are organised |
| NVIDIA CUDA C++ Programming Guide, AMD HIP Programming Guide | The ground truth for both platforms |
