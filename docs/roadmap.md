# Roadmap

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

| Version | What gets built | Requirements | Done when |
|---|---|---|---|
| **v0.0** | Repo, requirements, platform matrix, architecture, benchmark protocol | – | This set of documents is reviewed and agreed |
| **v0.1** | GPT-2 in the engine's own model code on GPU; offline `generate`; reference backend; device detection; **vLLM baseline** run on the same GPU | FR-M1, FR-M3, FR-M4, FR-A6, NFR-X6, NFR-C1 | Logits match Hugging Face; CPU tests pass in CI; first vLLM numbers saved |
| **v0.2** | HTTP server: completions + chat, SSE streaming, cancellation, health/metrics; load generator | FR-A1–A7, FR-O1, FR-O3 | Load test gives TTFT / ITL / p50 / p95 at 1–64 users, one request at a time |
| **v0.3** | **Continuous batching** scheduler (contiguous KV per request for now) | FR-S1, FR-S2, FR-S5, NFR-C2 | Same greedy tokens as v0.2; throughput against users chart; NFR-P3 checked |
| **v0.4** | **Paged KV cache** + block manager; attention through block tables in plain PyTorch | FR-K1, FR-K2, FR-K6 | Same tokens; memory waste measured (NFR-P5); max users that fit |
| **v0.5** | **Own Triton paged-attention decode kernel** | FR-G1, NFR-C3 | Matches reference over the shape grid; speed against v0.4; runs on NVIDIA **and AMD** |
| **v0.6** | **Own Triton prefill attention** (FlashAttention style) | FR-G2 | Matches reference; prefill speed against PyTorch SDPA |
| **v0.7** | **GPU graphs** for decode | FR-E1 | Step time before/after per batch size; same tokens |
| **v0.8** | Prefix caching on blocks | FR-K3 | Hit rate; NFR-P4 checked |
| **v0.9** | Llama-family models: Qwen2.5 and Llama 3.x (RoPE, RMSNorm, SwiGLU, GQA) | FR-M2, FR-E2 | Logits match Hugging Face; all earlier features work on them |
| **v0.10** | Scheduler: chunked prefill, preemption, limits | FR-S3, FR-S4 | p95 TTFT under mixed long/short prompts before/after |
| **v0.11** | **int8 KV cache with fused dequantise in the kernel** (and FP8 where supported) | FR-K4, FR-K5, FR-G3, NFR-C4 | Memory ÷ ~4; quality change reported; speed against the CPU result from llm-serving-on-cpu |
| **v0.12** | Fused RMSNorm / RoPE / SwiGLU; GPU sampling | FR-G4–G6 | Each fusion's gain measured; profile before/after |
| **v1.0** | Profiling + roofline; full comparison with vLLM on NVIDIA and AMD; platform matrix filled with tested results; Docker images | FR-O4, NFR-P1, NFR-P2, NFR-X1–X4, NFR-D3 | Honest results table: where it wins, where it loses, why |
| later | Tensor parallel, speculative decoding, MoE, weight int4, structured output, a CUDA/HIP hand kernel | FR-E4, FR-E5, FR-M5, FR-G7, FR-G8, FR-A8 | One at a time, same recipe |

## Posts (suggested, each with own numbers)
- v0.3: "Continuous batching: 1 user vs 32 users on my own engine"
- v0.5: "My first GPU kernel: paged attention in Triton, running on NVIDIA and AMD"
- v0.7: "CUDA graphs made each decode step X× faster"
- v0.11: "On CPU my int8 KV cache was 25% slower. On GPU with a fused kernel: …"
- v1.0: "I built a mini vLLM with my own kernels. Here's how it compares to the real thing."
