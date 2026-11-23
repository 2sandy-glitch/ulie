# Roadmap

> **23 Nov 2026: draft, under review.** Phase 0 research ([research/](research/README.md)) will produce the
> end-to-end PRD ([prd/](prd/README.md)); this file is rewritten from it. Open conflicts with the
> owner's research brief are listed in research/README.md ("Decisions to re-examine").

One version at a time. Every version follows the same steps:
1. Learn the concept first (short notes, quiz).
2. Write the tests.
3. Build.
4. Measure with [benchmarking.md](benchmarking.md).
5. Write up, including problems, decisions and what didn't work.
6. Owner reviews.
7. Commit.
8. Optionally, a LinkedIn post.

Requirement IDs come from [requirements.md](requirements.md).

## Part 1: foundations (CPU, no GPU needed)
| Version | What gets built | Requirements | Done when |
|---|---|---|---|
| **v0.0** | Repo, requirements, platform matrix, architecture, benchmark protocol | – | Documents reviewed and agreed |
| **v0.1** | CMake project with presets, CI on Linux/Windows/macOS (CPU), clang-format/tidy, GoogleTest; `Tensor` view and dtypes; **safetensors reader**; `config.json` reader | FR-M3, FR-M4, NFR-Q1, NFR-Q3 | GPT-2 weights load; every tensor's shape and checksum match a Python dump |
| **v0.2** | **BPE tokenizer** (GPT-2 first, then Qwen/Llama vocabularies) | FR-M5, NFR-C5 | Identical ids to Hugging Face on the test corpus |
| **v0.3** | **GPT-2 forward pass on CPU** (fp32), greedy and sampled generation; `tinyserve generate` | FR-M1, FR-A6, NFR-C1 | Logits match Hugging Face within 1e-4; same greedy text |

## Part 2: onto the GPU
| Version | What gets built | Requirements | Done when |
|---|---|---|---|
| **v0.4** | CUDA backend: memory pool, streams, RAII handles; cuBLAS GEMM; own kernels for embedding, LayerNorm, GELU, softmax, residual; naive attention; **vLLM and llama.cpp baselines** on the same GPU | FR-K7, FR-G4, FR-G6, NFR-Q4 | GPT-2 on GPU matches the CPU path; first numbers next to vLLM / llama.cpp |
| **v0.5** | **HIP build of the same source** (`gpu_compat.h`), hipBLAS; run on a rented AMD GPU | NFR-X1, NFR-X6 | Same tests pass on AMD; numbers saved |
| **v0.6** | HTTP server: completions + chat, SSE streaming, cancellation, health/metrics; load generator | FR-A1–A7, FR-O1, FR-O3 | Load test gives TTFT / ITL / p50 / p95 at 1–64 users, one request at a time |

## Part 3: serving
| Version | What gets built | Requirements | Done when |
|---|---|---|---|
| **v0.7** | **Continuous batching** scheduler and engine thread (contiguous KV per request for now) | FR-S1, FR-S2, FR-S5, FR-E3, NFR-C2 | Same greedy tokens; throughput against users chart; NFR-P3 checked |
| **v0.8** | **Paged KV cache** + block manager | FR-K1, FR-K2, FR-K6 | Same tokens; memory waste measured (NFR-P5); max users that fit |
| **v0.9** | **Own paged-attention decode kernel** | FR-G1, NFR-C3 | Matches the CPU twin over the shape grid; faster than naive; runs on NVIDIA **and AMD** |
| **v0.10** | **Own FlashAttention-style prefill kernel** | FR-G2 | Matches; prefill speed against naive and against FlashAttention where available |
| **v0.11** | **GPU graphs** for decode | FR-E1 | Step time before/after per batch size; same tokens |
| **v0.12** | Prefix caching on blocks | FR-K3 | Hit rate; NFR-P4 checked |

## Part 4: modern models and optimisation
| Version | What gets built | Requirements | Done when |
|---|---|---|---|
| **v0.13** | Llama-family layers: RoPE, RMSNorm, SwiGLU, GQA; Qwen2.5 and Llama 3.x; chat templates; bf16 | FR-M2, FR-M6, FR-E2 | Logits match Hugging Face; all earlier features work on them |
| **v0.14** | Chunked prefill, preemption, limits | FR-S3, FR-S4 | p95 TTFT under mixed long/short prompts before/after |
| **v0.15** | **int8 KV with fused dequantise in the attention kernel**; FP8 where supported | FR-K4, FR-K5, FR-G3, NFR-C4 | Memory ÷ ~4; quality change reported; speed against the CPU result from llm-serving-on-cpu |
| **v0.16** | GPU sampling (top-k / top-p); kernel fusions (RMSNorm+residual, RoPE into attention, SwiGLU) | FR-G4, FR-G5 | Each fusion's gain measured; profile before/after |
| **v1.0** | Profiling (Nsight Systems / Compute, rocprof) + roofline; full comparison with vLLM and llama.cpp on NVIDIA and AMD; platform matrix filled with tested results; Windows build verified; Docker images | FR-O4, NFR-P1, NFR-P2, NFR-X1–X5, NFR-D3, NFR-C6 | Honest results table: where it wins, where it loses, why |
| later | Own GEMM with tensor/matrix cores, tensor parallel, speculative decoding, MoE, weight int4, structured output, C API, Metal | FR-G7, FR-E4, FR-E5, FR-M8, FR-G8, FR-A8, FR-A9, FR-E6 | One at a time, same recipe |

Part 1 needs no GPU at all, so it can start on his own machine right away.

## Posts (suggested, each with own numbers)
- v0.2: "I wrote a BPE tokenizer in C++ that matches Hugging Face token for token"
- v0.4/v0.5: "My first CUDA kernels, and the same code running on an AMD GPU"
- v0.7: "Continuous batching: 1 user vs 32 users on my own C++ engine"
- v0.9: "Paged attention, my own kernel, NVIDIA and AMD"
- v0.11: "CUDA graphs made each decode step X× faster"
- v0.15: "On CPU my int8 KV cache was 25% slower. On GPU with a fused kernel: …"
- v1.0: "I built an LLM inference engine in C++ with my own kernels. Here's how it compares to vLLM
  and llama.cpp."
