# Benchmark protocol (superseded)

> **Superseded on 2026-11-30 by [../developer-guide/benchmarking.md](../developer-guide/benchmarking.md).** Kept as design history. Do not edit.

**Status:** v1 protocol, 2026-11-23; used by NFR-P05 and ADR-0021.

Every published number follows this. If a run breaks a rule, it is thrown away, not adjusted.

## Rules
1. **Same GPU, same model, same precision, same prompts** for ULIE, vLLM and llama.cpp (`llama-server`, with the same model converted to GGUF at the same precision). Their settings are written down (version, `max_num_seqs`, `gpu_memory_utilization`, parallel slots, whether prefix caching and graphs are on).
2. **Warm-up** (kernel compilation, graph capture, autotuning) is excluded and reported on its own.
3. **3 runs**; report the **median and min–max**.
4. Save `environment.json` with every result:
   - GPU name, memory and driver
   - CUDA or ROCm version
   - compiler and its version, CMake preset, build type
   - OS
   - engine git commit
   - date
   - all settings
5. Nothing else runs on the GPU during a benchmark; record `nvidia-smi` / `rocm-smi` before and after.
6. Raw output (CSV/JSON) goes into `results/<version>/`. Charts are made from those files only.

## What is measured
| Kind | Metrics |
|---|---|
| Online (server under load) | TTFT, ITL, end-to-end latency (p50 / p95 / p99), output tokens/s, requests/s, at 1, 2, 4, 8, 16, 32, 64, 128 concurrent users, plus the 1/10/50/100 load-test levels (PRD 14) |
| Offline (batch) | Total output tokens/s for N prompts |
| Kernels | Time per call over a shape grid, against the CPU twin, the naive GPU version, and FlashAttention / vendor libraries where available |
| Memory | Weights, KV pool, KV used, waste % |
| Quality | Logit difference against Hugging Face; WikiText-2 perplexity; % identical greedy tokens |

## Workloads
- **Fixed lengths:** input 128 / 512 / 2,048 tokens, output 128 / 512.
- **Shared prefix:** 8 system prompts of about 1,000 tokens, each followed by a short unique question.
- **Mixed:** a public chat dataset sample (for example ShareGPT-style prompts), with lengths kept as they are.

## Roofline
For decode, the limit is memory bandwidth: every token reads all weights plus the KV. The
calculation:
- Bytes per step = weights + KV read.
- Best possible tokens/s = bandwidth ÷ bytes per step.

The result is shown against the measured speed. The GPU's bandwidth comes from its spec sheet and
a measured copy benchmark.
