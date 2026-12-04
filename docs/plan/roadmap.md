# Roadmap

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0-v0.6.0 (December 2026), then v0.7+, v1.0 and v1.x

The releases in order. v0.1.0 to v0.6.0 are all built in December 2026 ([D37](../decisions.md)); their contents and gates are in [scope.md](scope.md), their dates in [timeline.md](timeline.md). This page keeps the order and what comes after December. It condenses the old milestones M1-M5 and MVP pages ([design-history/](../design-history/milestones.md)) and section 6 of [research/improvements.md](../research/improvements.md#6-revised-roadmap-proposal).

## 1. Rules

| Rule | Detail |
|---|---|
| December has fixed dates; later releases do not | v0.1.0 to v0.6.0 follow [timeline.md](timeline.md). After December a release ships when its done-checks pass |
| Generality stays | Every feature detects hardware at run time and has a fallback ([D23](../decisions.md)) |
| Numbers are roofline % per device | No fixed targets for one GPU. Comparisons use interleaved runs ([benchmarking](../developer-guide/benchmarking.md)) |
| Design changes need an RFC | New interfaces, dependencies or changed decisions go through [docs/rfcs/](../rfcs/README.md) ([D35](../decisions.md)) |
| Order can change | Issues and measurements re-order this list. A slip is written in the release notes |

## 2. December 2026: v0.1.0 to v0.6.0

| Release | Theme | Main items | Gate |
|---|---|---|---|
| **v0.1.0** | First release | Llama-layout models on CPU, CUDA and HIP; paged KV; continuous batching; prefix cache; OpenAI API; test kit | [scope.md §4](scope.md#4-versions) |
| **v0.2.0** | Serving basics | Decode graphs, int8 KV, `n` > 1 with copy-on-write, logprobs, Docker images, Mistral with sliding window, admission control | [scope.md §4](scope.md#4-versions) |
| **v0.3.0** | Big models on small cards | INT4 weight-only (GPTQ/AWQ, own GEMV, Marlin-style GEMM), GGUF reader, FP8 KV (experimental on Ampere) | [scope.md §4](scope.md#4-versions) |
| **v0.4.0** | Speed | FlashInfer fast path, own FlashAttention-style prefill, overlap scheduling at depth 2, radix prefix index; each on only if its A/B wins | [scope.md §4](scope.md#4-versions) |
| **v0.5.0** | More models and GPUs | MoE (naive path and grouped GEMM), layer split, TP=2 | [scope.md §4](scope.md#4-versions) |
| **v0.6.0** | API breadth | Structured outputs, Qwen/Hermes tool calls, Anthropic Messages API, Responses API subset | [scope.md §4](scope.md#4-versions) |

## 3. After December

| Release | Theme | Main items | Done when |
|---|---|---|---|
| **v0.7+** | Catch-up | Anything cut in December or still marked experimental; SIGTERM drain; penalties; optional proofs on rented cards (70B INT4 on a 48 GB card, one AMD run, FP8 KV on Ada or Hopper) if not done in December | Each item passes the gate it missed |
| **v1.0** | Production hardening | Worker mode with restart; SBOM, reproducible builds and attestations; release gates (sanitizers, soak, load); compatibility matrix filled from results JSON; every README number generated from results | All v1.0 Musts mapped to a passing test; INT4 stays a v1.0 Must ([D32](../decisions.md)) |

## 4. After v1.0 (v1.x)

| Item | Note |
|---|---|
| Speculative decoding | Suffix decoding first (no draft model: guesses from a suffix tree over the prompt, the output and earlier responses; covers n-gram lookup), then a draft model. Needs the k-token verify step (seam exists from v0.1.0), KV rollback of rejected tokens (paged KV: shorten the block table) and an acceptance rule in the sampler. Check: greedy output with it equals greedy output without it, bit for bit. Prior work: SuffixDecoding (arXiv 2411.04975), vLLM v0.34 GPU version. Santhosh, 2026-12-04 |
| More backends | Intel, Apple (Metal) and Vulkan, each behind the same device layer |
| Intel GPU (XPU) | SYCL / oneAPI backend for Arc and Data Center GPU Max, behind the device layer. vLLM ships it; ULIE v1 does not ([ADR-0008](../adr/0008-platform-support-tiers.md): designed for, not built). Needs an Intel card to validate. Santhosh, 2026-12-04 |
| Huawei Ascend (NPU) | CANN backend behind the device layer. vLLM ships it as a plugin; ULIE v1 does not. Needs Ascend hardware or a cloud instance to validate. Santhosh, 2026-12-04 |
| Nightly builds | A scheduled CI job that publishes nightly binaries and Docker images next to the tagged stable releases, as vLLM does. Starts after the ST5 Docker images and once CI runs regularly. Santhosh, 2026-12-04 |
| Python package | Optional `pip` / `uv` install that wraps the `ulie` binary, for users who expect vLLM-style installs. The engine stays one native binary. Santhosh, 2026-12-04 |
| Hybrid linear attention | Qwen3.5 Gated DeltaNet path through the reserved state cache kind |
| Memory tiers | CPU KV offload, block export and import |
| Adapters | LoRA |
| Rust router (`ulie-router`) | A separate Rust program in front of several `ulie serve` instances: load balancing, prefix-aware routing from KV events, health checks, retries. Same pattern as the Hugging Face TGI router and the SGLang router. The engine and its API stay in C++. Needs an RFC first ([D35](../decisions.md)). Santhosh, 2026-12-02 |

## 5. Where the old milestones went

| Old milestone | Now |
|---|---|
| M1 Foundations on CPU | v0.1.0 (CP0, CP1) |
| M2 GPU and API | v0.1.0 (CP2, CP3); AMD runs stay compile-only plus an optional rental |
| M3 Serving core (MVP) | v0.1.0 core (CP2, CP4) plus v0.2.0 |
| M4 Models and optimisation | v0.3.0, v0.4.0, v0.5.0 (December) |
| M5 Production (v1.0) | v0.6.0 (December) and v1.0 |
| After v1.0 | v1.x |
