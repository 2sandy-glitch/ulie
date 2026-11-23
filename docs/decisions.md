# Decisions

Short records of real choices: what was decided, the options, why. Newest at the bottom. A
replaced decision stays here, marked as superseded, so the reasoning isn't lost.

## D1. Build an LLM inference engine for GPUs (23 Nov 2026)
- **Decision:** a from-scratch LLM serving engine with its own GPU kernels, for NVIDIA and AMD,
  measured against vLLM.
- **Why:** inference engineering (memory, batching, kernels, latency/throughput) is the skill
  this project should prove. A CPU-only engine was considered first; GPU was chosen because
  real serving and real kernels run on GPUs.
- **Not this:** a video-analytics or general model-serving platform; this is only for LLMs.

## D2. Triton as the main kernel language: **superseded by D6**
- Was: Triton kernels from Python, one source for NVIDIA and AMD.
- Replaced because official Triton is Linux-only, which conflicts with the Windows requirement,
  and because the engine moved to C++ (D6).

## D3. Platform tiers instead of "everything equally"
- **Decision:** Tier 1 / 2 / 3 as in [platform-support.md](platform-support.md).
- **Why:** one person can't test every OS × CPU × GPU at every release. Tiers keep the claim
  honest and still let the engine run everywhere through the CPU path.

## D4. Python engine, one process: **superseded by D6**
- Was: Python engine loop with PyTorch.

## D5. Licence: Apache-2.0
- Standard for ML infrastructure projects (vLLM, SGLang and Triton use permissive licences).
  The repo is private for now; the licence matters when it is made public.

## D6. The whole engine in C++, kernels in CUDA C++ compiled for AMD with HIP (23 Nov 2026)
- **Options considered:**

| Option | Result |
|---|---|
| Python + Triton | Fastest to build. But two layers, official Triton is Linux-only, and Windows/ARM become second-class |
| Rust | Excellent for the server and engine (mistral.rs, candle). But GPU kernels still have to be CUDA C, and AMD support in Rust is weak: not one language in practice |
| Go | Fine for a router in front of engines. No serious GPU libraries, and garbage-collection pauses hurt the token loop. Rejected |
| **C++ + CUDA/HIP** | **Chosen.** The only option that is truly one language from the HTTP socket down to the kernels |

- **Why C++:**
  - The owner's requirement is Linux + Windows + ARM, NVIDIA + AMD. C++ compiles natively on all of them.
  - HIP lets one kernel source serve both vendors (llama.cpp does this).
  - The result is one binary with no Python at run time.
  - It's also how production engines' cores are built (TensorRT-LLM, llama.cpp), and it teaches the hardware in depth.
- **Cost, accepted:**
  - About 2–3× more work than Python + Triton.
  - The plumbing is built by hand or with small libraries: safetensors reader, tokenizer, HTTP server via cpp-httplib, GEMM via cuBLAS/hipBLAS.
  - Iterating on notebooks is clumsier, so a rented GPU with SSH is the main dev machine for GPU work.
  - Part 1 of the roadmap (loader, tokenizer, CPU forward pass) needs no GPU and starts first.
- **Python remains** only in `tools/`: reference outputs from Hugging Face and charts.

## D7. Vendor libraries for GEMM, own kernels for everything LLM-specific
- **Decision:** cuBLAS(Lt) / hipBLAS(Lt) for matrix multiplies. Attention, norms, RoPE, sampling
  and KV handling are hand-written. An own GEMM comes later (FR-G7) as a learning step, compared
  against the libraries.
- **Why:** a competitive GEMM is a project of its own; the serving-specific kernels are where
  this engine's learning and differences are.
