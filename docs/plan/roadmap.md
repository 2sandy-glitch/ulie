# Roadmap after December

**Owner:** Santhosh · **Status:** draft · **Last updated:** 2026-11-30 · **Applies to:** v0.2 to v1.0 (after v0.1.0)

What comes after v0.1.0. It condenses the old milestones M1-M5 and MVP pages ([design-history/](../design-history/milestones.md)) and section 6 of [research/improvements.md](../research/improvements.md#6-revised-roadmap-proposal). Decision [D26](../decisions.md) makes M1-M5 the long-term roadmap; this page is that roadmap in release order.

## 1. Rules

| Rule | Detail |
|---|---|
| Steps, not dates | A release ships when its done-checks pass. Only v0.1.0 has fixed dates ([timeline.md](timeline.md)) |
| Generality stays | Every feature detects hardware at run time and has a fallback ([D23](../decisions.md)) |
| Numbers are roofline % per device | No fixed targets for one GPU. Comparisons with other engines use interleaved runs ([benchmarking](../developer-guide/benchmarking.md)) |
| Design changes need an RFC | New interfaces, dependencies or changed decisions go through [docs/rfcs/](../rfcs/README.md) ([D35](../decisions.md)) |
| Order can change | Issues and measurements re-order this list. A slip is written in the release notes |

## 2. Releases

| Release | Theme | Main items | Done when |
|---|---|---|---|
| **v0.1.0** (2026-12-24) | First release | See [scope.md](scope.md) | Go/no-go by Santhosh |
| **v0.2** | Finish serving basics | Anything cut from v0.1.0 (chunked prefill or prefix cache if slipped); December stretch items: decode graphs, int8 KV, `n` > 1 with copy-on-write, logprobs, Docker images (CPU, CUDA, ROCm), Mistral; admission control (503), drain on SIGTERM, penalties | Invariance tests for each feature; 1-hour soak on CPU and one GPU |
| **v0.3** | Big models on small cards | INT4 weight-only (GPTQ/AWQ loader, own dequant GEMV, Marlin-style GEMM); GGUF reader with strict checks; FP8 KV where the device supports it | Qwen3-32B INT4 runs on a 24 GB card; quality report vs the FP16 model |
| **v0.4** | Attention and scheduling speed | FlashInfer fast path where it builds; own FlashAttention-style prefill; overlap scheduling at depth 2, kept only if the A/B wins; radix prefix index, kept only if it beats the hash index | Before/after tables in roofline %, misses included |
| **v0.5** | More models and GPUs | MoE (Qwen3-MoE first); layer split across GPUs; tensor parallelism (TP=2 first) | 70B INT4 on one 48 GB card; TP=2 golden test |
| **v0.6** | API breadth | Structured outputs (JSON schema) and one tool-call family; Anthropic Messages API; Responses API subset | Each API passes its official SDK test |
| **v1.0** | Production release | Worker mode with restart; SBOM, reproducible builds and attestations; release gates (sanitizers, soak, load); compatibility matrix filled from results JSON; every README number generated from results | All v1.0 Musts mapped to a passing test; INT4 is a v1.0 Must ([D32](../decisions.md)) |

## 3. After v1.0 (v1.x)

| Item | Note |
|---|---|
| Speculative decoding | n-gram first, then a draft model; the k-token step seam exists from v0.1.0 |
| More backends | Intel, Apple (Metal) and Vulkan, each behind the same device layer |
| Hybrid linear attention | Qwen3.5 Gated DeltaNet path through the reserved state cache kind |
| Memory tiers | CPU KV offload, block export and import |
| Adapters | LoRA |

## 4. Where the old milestones went

| Old milestone | Now |
|---|---|
| M1 Foundations on CPU | v0.1.0 (CP0, CP1) |
| M2 GPU and API | v0.1.0 (CP2, CP3); AMD runs move to Santhosh's machines in December testing |
| M3 Serving core (MVP) | v0.1.0 core (CP2, CP4) plus v0.2 |
| M4 Models and optimisation | v0.3, v0.4, v0.5 |
| M5 Production (v1.0) | v0.6 and v1.0 |
| After v1.0 | v1.x |
