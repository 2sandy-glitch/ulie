# Decisions

Short records of real choices: what was decided, the options, why. Newest at the bottom.

## D1. Build an LLM inference engine for GPUs (23 Nov 2026)
- **Decision:** a from-scratch LLM serving engine with its own GPU kernels, for NVIDIA and AMD,
  measured against vLLM.
- **Why:** inference engineering (memory, batching, kernels, latency/throughput) is the skill
  this project should prove. A CPU-only engine was considered first; GPU was chosen because
  real serving and real kernels run on GPUs.
- **Not this:** a video-analytics or general model-serving platform; this is only for LLMs.

## D2. Triton as the main kernel language
- **Options:** CUDA C++ only; CUDA + HIP twins; Triton; vendor libraries only.
- **Decision:** Triton first. One source runs on NVIDIA and AMD, it's what modern engines use for
  custom kernels, and it is learnable. One hand-written CUDA/HIP kernel comes later (FR-G8) to
  show the low-level path.
- **Cost:** official Triton is Linux only, so native Windows needs the community `triton-windows`
  package (Tier 2), and Apple/Intel use the reference path (Tier 3).

## D3. Platform tiers instead of "everything equally"
- **Decision:** Tier 1 / 2 / 3 as in [platform-support.md](platform-support.md).
- **Why:** one person can't test every OS × CPU × GPU at every release. Tiers keep the claim
  honest and still let the engine run everywhere through the reference path.

## D4. Python engine, one process
- **Decision:** Python for the engine loop, scheduler and API; one process first.
- **Why:** fast to build and read; GPU graphs and batching hide most Python overhead. Revisit
  only if profiles show the host side is the bottleneck.

## D5. Licence: Apache-2.0
- Standard for ML infrastructure projects (vLLM, SGLang and Triton use permissive licences).
  The repo is private for now; the licence matters when it is made public.
