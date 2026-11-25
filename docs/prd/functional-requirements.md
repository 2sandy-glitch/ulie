# 8. Functional requirements

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:**
[recommended-stack](../research/recommended-stack.md) §3, §4, §6, §8;
[inference-fundamentals](../research/domains/inference-fundamentals.md) F6-F8;
[scheduling-and-batching](../research/domains/scheduling-and-batching.md);
[memory-and-kv-cache](../research/domains/memory-and-kv-cache.md);
[quantization-and-optimization](../research/domains/quantization-and-optimization.md);
[testing-and-benchmarking](../research/domains/testing-and-benchmarking.md);
[vllm](../research/engines/vllm.md), [llama-cpp](../research/engines/llama-cpp.md);
[ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [ADR-0005](../adr/0005-backend-abstraction.md),
[ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md),
[ADR-0017](../adr/0017-token-budget-step-scheduler.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md);
[decisions](../decisions.md) D10, D12, D14, D15; [architecture](../architecture.md) §4.3-4.6.

This section says **what the engine core does** between "tokens in" and "tokens out". It covers
five areas:

| Prefix | Area | Plain meaning |
|---|---|---|
| FR-D | Decoding and sampling | How the next token is picked and when a request stops |
| FR-S | Scheduling and batching | Which requests run in each step, and how many tokens each gets |
| FR-K | KV cache and memory | Where the model's memory of past tokens lives, and how it is shared |
| FR-G | Ops and kernels | The maths operations, on CPU and GPU, and who writes each one |
| FR-E | Execution | How one step runs on a device: batch layout, precision, graphs |

Models, formats and the tokenizer are in [section 7](model-support.md) (FR-M). The HTTP API,
CLI and finish-reason mapping are in [section 9](api.md) (FR-A). Speed, memory, reliability,
security, logging and metrics targets live in [nfr.md](../nfr.md) (NFR-*). Design rules are in
[section 5](architecture.md) (AR-*). This section points to those IDs and never
restates them.

**Columns.** Priority: Must / Should / Could / Later / Won't (meanings in the [README](README.md)).
First milestone: when the requirement is first checked. M1-M5: see [README](README.md#milestones).

**In short**
- The sampler, scheduler, KV cache manager and serving-specific kernels are ours; GEMM and fast prefill attention are reused.
- One token-budget step scheduler (a port of the vLLM V1 design) does continuous batching, chunked prefill and preemption.
- KV memory is a paged block pool with a hash-chain prefix cache.
- Every op has a CPU reference; every GPU kernel is tested against it.
- Features such as batching, paging and graphs must not change the output.

---

## 8.1 Decoding and sampling (FR-D)

How a request turns logits into tokens. The sampler is built by us (CPU reference first, GPU
kernel in FR-G06). One fixed order of operations is used everywhere and written down, because
the order changes the result (temperature changes which tokens survive top-p)
([inference-fundamentals F6](../research/domains/inference-fundamentals.md)).

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-D01 | **Prefill and decode.** Prefill runs all prompt tokens (or a chunk of them) through the model and fills the KV cache. Decode then adds one token per step per request, reading the KV cache | Must | Logits after prefill + N decode steps equal one full forward pass over all tokens (CPU FP32, max abs diff ≤ ~1e-4) | M1 | [inference-fundamentals](../research/domains/inference-fundamentals.md), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| FR-D02 | **Basic sampling:** greedy, temperature, top-k, top-p, min-p. Temperature 0 means greedy (argmax). Sampling runs on FP32 logits | Must | Masks checked exactly on fixed logits; chi-square test on 10k samples vs softmax(logits/T) after masks, p > 0.01 | M1 | [inference-fundamentals F6](../research/domains/inference-fundamentals.md), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| FR-D03 | **One documented order:** logit masks and bias → penalties → temperature → top-k → top-p → min-p → draw. The same order on CPU and GPU. The order is checked against HF `generate` on greedy cases; vLLM's exact order was not re-read by the research (unverified), so we do not claim to match it | Must | Unit test per step of the chain; doc page lists the order; greedy cases match HF | M1 | [inference-fundamentals F6](../research/domains/inference-fundamentals.md) |
| FR-D04 | **Seeded, per-request randomness.** Each request has its own random stream from its `seed` (or a random seed if none). Another request joining or leaving the batch does not change this request's random draws | Must | Same request + seed twice gives the same tokens on the same build and device. On CPU FP32 the result is also the same alone and inside a batch of 8 | M1 (CPU), M2 (GPU) | [inference-fundamentals F6](../research/domains/inference-fundamentals.md) |
| FR-D05 | **GPU determinism limit is documented.** On GPU, changing batch size may change logits slightly, so outputs may differ across batch sizes. The docs say so; tests use logprob-closeness rules, not bit equality, across batch sizes | Must | Doc page exists; the GPU equivalence test (FR-E07) uses the tolerance rule | M2 | [inference-fundamentals F6](../research/domains/inference-fundamentals.md), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| FR-D06 | **Stop on token:** EOS id(s) from the model's generation config (several allowed), `stop_token_ids`, `max_tokens`, and the context limit. Token-id checks run before detokenizing | Must | One unit test per condition, including a model with two EOS ids | M1 | [inference-fundamentals F7](../research/domains/inference-fundamentals.md) |
| FR-D07 | **Stop strings across token boundaries.** `stop` strings are matched on decoded text. While streaming, up to (longest stop string − 1) characters are held back so a stop string split over tokens is never sent. Stop text is not included in the output by default | Must | Tests where the stop string spans 2 and 3 tokens; streamed text equals non-streamed text | M1 | [inference-fundamentals F7](../research/domains/inference-fundamentals.md), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| FR-D08 | **`ignore_eos` and `min_tokens`.** `ignore_eos` keeps generating past EOS (the fixed-output benchmark workloads in [nfr.md §1](../nfr.md) need it). `min_tokens` masks EOS and stop ids until reached | Must (`ignore_eos`); Should (`min_tokens`) | Unit tests on fixed logits; a fixed 128-token output run returns exactly 128 tokens | M2 | [inference-fundamentals F7](../research/domains/inference-fundamentals.md), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| FR-D09 | **Penalties:** `presence_penalty`, `frequency_penalty` (OpenAI-style, additive) and `repetition_penalty` (CTRL-style, multiplicative) | Should | Compared with HF `LogitsProcessor` on fixed logits and token histories | M2 | [inference-fundamentals F6](../research/domains/inference-fundamentals.md), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| FR-D10 | **Log-probabilities:** the chosen token's logprob and the top-N (N capped by the API limit) for each output token. The docs state which distribution they come from (default: the model's raw log-softmax, before penalties and temperature) | Must | Compared with HF reference logprobs (tolerance rule of [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md)) | M2 | [recommended-stack §1](../research/recommended-stack.md), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| FR-D11 | **Prompt logprobs** (logprob of each prompt token), needed by lm-evaluation-harness loglikelihood tasks. The exact lm-eval request shape is unverified, so this is checked by running lm-eval | Should | One lm-eval loglikelihood task runs against `/v1/completions` and matches HF within tolerance. API side: FR-A23 | M4 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| FR-D12 | **Per-request token-mask hook.** The sampler accepts an optional allowed-token mask per request per step. This is the seam for grammar-constrained decoding | Should | Unit test: a mask that allows one token forces that token | M4 | [recommended-stack §1](../research/recommended-stack.md), [api-and-serving](../research/domains/api-and-serving.md) |
| FR-D13 | **Grammar-constrained decoding** through a `GrammarBackend` interface, XGrammar first, llguidance second. The API side is in [section 9](api.md) | Later (v1.x) | JSON-schema outputs always parse; mask cost per step reported | after v1.0 | [recommended-stack §1](../research/recommended-stack.md), [api-and-serving](../research/domains/api-and-serving.md) |
| FR-D14 | **`logit_bias`** per token id | Could | Unit test on fixed logits | M4 | [inference-fundamentals F6](../research/domains/inference-fundamentals.md) |
| FR-D15 | **`n` > 1 choices** for one prompt, sharing the prompt's KV blocks by ref count (FR-K05). Engine side of FR-A26 | Should | n = 4 run: prompt blocks are shared (ref count 4); each choice matches a separate run with its own seed | M3 | [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md) |
| FR-D16 | **Speculative decoding:** n-gram drafts first, EAGLE later, verified with lossless rejection sampling. Uses the k-token step (FR-S09) | Later | Output distribution equals non-speculative (statistical test); speed-up at batch 1 reported | after v1.0 | [inference-fundamentals](../research/domains/inference-fundamentals.md), [scheduling-and-batching F10](../research/domains/scheduling-and-batching.md) |

NaN or Inf logits fail only the affected request: owned by NFR-R07. Finish reasons and their
OpenAI names (`stop`, `length`) are owned by FR-A in [section 9](api.md).

## 8.2 Scheduling and batching (FR-S)

The scheduler is a C++ port of the vLLM V1 design (Apache-2.0, credited; version studied:
v0.34.0). Each step it writes a plan `{request: num_tokens}` under one token budget: running
requests first, then waiting ones. Chunked prefill, prefix hits and preemption all fall out of
that one rule ([scheduling-and-batching F2-F3](../research/domains/scheduling-and-batching.md),
[ADR-0017](../adr/0017-token-budget-step-scheduler.md)). It is pure CPU logic, so it is built and
tested on the laptop with a fake model runner.

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-S01 | **Continuous batching.** Requests join and leave the running batch at every step. A new request never waits for the whole batch to finish | Must | Integration test: a second request starts streaming while the first is still decoding. Batching gain is NFR-P17 | M3 | [scheduling-and-batching F1](../research/domains/scheduling-and-batching.md) |
| FR-S02 | **Unified token-budget step.** One plan per step gives each scheduled request a token count (prompt chunk, 1, or k). Prefill and decode work mix in the same step. Total tokens never exceed the budget (budget setting: NFR-SC11) | Must | Fake-runner trace replay: every plan is within budget; step trace shows mixed steps | M3 | [scheduling-and-batching F2-F3](../research/domains/scheduling-and-batching.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md) |
| FR-S03 | **Decode-first order with a long-prefill cap.** Running decodes are served before new prefill work. One request's prefill chunk per step is capped, so a long prompt cannot take the whole budget. A prefill-first switch is added only if measurements justify it | Must | Trace replay with one 4k-token prompt and 16 decoders: decoders get a token every step; chunk sizes ≤ cap. Latency effect is NFR-P13 | M3 | [scheduling-and-batching](../research/domains/scheduling-and-batching.md) Recommendation |
| FR-S04 | **Chunked prefill.** A prompt longer than the remaining budget or the cap is split over several steps. A chunk can start after cached prefix blocks | Must | Logits for a chunked prompt equal one unchunked prefill (CPU FP32 exact; GPU logprob-close) | M3 | [scheduling-and-batching F2](../research/domains/scheduling-and-batching.md) |
| FR-S05 | **Preemption by recompute (GPU backends).** When KV blocks run out, the victim (latest admitted under FCFS, lowest priority later) loses all its blocks and goes back to the waiting queue; it recomputes when resumed. All-or-nothing. Behaviour target is NFR-R03 | Must | Overfill test: all requests finish; outputs equal a run without memory pressure | M3 | [scheduling-and-batching F6](../research/domains/scheduling-and-batching.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md) |
| FR-S06 | **No-evict admission mode.** A request is admitted only when blocks for its whole `prompt + max_tokens` can be reserved, so it is never preempted. Default on the CPU backend, where recompute is very slow; a setting on GPU | Must | CPU trace replay under memory pressure: zero preemption events; new work waits in the queue | M3 | [scheduling-and-batching F6](../research/domains/scheduling-and-batching.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md) |
| FR-S07 | **FCFS and no starvation.** First come, first served by default. Under steady load below capacity, no request waits more than a bounded time | Must | Fake-runner fairness test: maximum queue wait is bounded and reported | M3 | [scheduling-and-batching F7](../research/domains/scheduling-and-batching.md) |
| FR-S08 | **`Policy` interface:** waiting-queue order and preemption-victim choice are a plug-in. FCFS is the v1 policy | Must | Unit test swaps in a test policy (reverse order) and the plans change as expected | M3 | [scheduling-and-batching](../research/domains/scheduling-and-batching.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md) |
| FR-S09 | **k-token steps with rollback.** A running request may get k > 1 new tokens in one step and roll back the ones that are rejected. This keeps speculative decoding (FR-D16) addable without a rewrite | Must (seam) | Fake-runner test: give k = 4, accept 2, roll back 2; block tables and counts are correct | M3 | [scheduling-and-batching F10](../research/domains/scheduling-and-batching.md), [recommended-stack §3](../research/recommended-stack.md) |
| FR-S10 | **Cancellation mechanics.** `abort(id)` is safe at any time: in the waiting queue, mid chunked prefill, mid decode, or while preempted. It takes effect at the next step boundary and frees all the request's blocks. Timing targets are NFR-R08 and NFR-R09 | Must | Trace replay fuzzes abort at random points; block accounting (NFR-M07) holds after each | M3 | [scheduling-and-batching F8](../research/domains/scheduling-and-batching.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md) |
| FR-S11 | **Narrow scheduler-to-KV interface.** The scheduler only calls `can_allocate`, `allocate_slots(req, n)`, `free(req)` and `prefix_hit(req)`. It never touches block internals | Must | Code review; the scheduler tests run against a fake KV manager | M3 | [scheduling-and-batching](../research/domains/scheduling-and-batching.md) Recommendation |
| FR-S12 | **Queue state for admission.** The scheduler exposes waiting count and waiting prompt tokens, so the serving layer can bound the queue. The bound and the 503 response are NFR-R10; the never-fits rejection is NFR-SC13 | Must | Unit test: counts match the queue after submit, schedule, abort | M3 | [scheduling-and-batching F8](../research/domains/scheduling-and-batching.md) |
| FR-S13 | **Fake model runner and trace replay.** A runner that returns scripted tokens with a step-time model, and a replayer for recorded request traces. All FR-S tests run in CPU CI with no model and no GPU | Must | CI job runs the scheduler suite on standard runners | M3 | [scheduling-and-batching](../research/domains/scheduling-and-batching.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) |
| FR-S14 | **Priority classes with aging**, so low priority cannot starve | Later | Fake-runner test: a low-priority request finishes within a bound under high-priority load | after v1.0 | [scheduling-and-batching F7](../research/domains/scheduling-and-batching.md), [feasibility](../research/feasibility.md) |
| FR-S15 | **Per-client fair scheduling (VTC)**, as an optional portfolio item | Later | Fairness test with two clients at different rates | after v1.0 | [scheduling-and-batching F7](../research/domains/scheduling-and-batching.md) |
| FR-S16 | **Overlap (async) scheduling:** prepare step n+1 while step n runs. Only after profiling shows host time matters (NFR-P28) | Later | Before/after step time; stop and cancel still correct | after v1.0 | [scheduling-and-batching F11](../research/domains/scheduling-and-batching.md), [sglang](../research/engines/sglang.md) |
| FR-S17 | **Swap-to-host preemption**. Reason: removed by vLLM V1; recompute is enough | Won't | Scope review | n/a | [scheduling-and-batching F6](../research/domains/scheduling-and-batching.md) |
| FR-S18 | **Disaggregated prefill/decode**. Reason: needs 2+ GPUs and RDMA, and does not raise throughput per vLLM docs. Only a KV hook is kept (FR-K14) | Won't | Scope review | n/a | [scheduling-and-batching F9](../research/domains/scheduling-and-batching.md) |

Owned elsewhere: one engine thread owns all scheduler and KV state (AR-08); max concurrent
sequences (NFR-SC10); max tokens per step (NFR-SC11); deadlines (NFR-R08); scheduler metrics
(NFR-M section 4).

## 8.3 KV cache and memory (FR-K)

The KV cache manager is ours: a paged block pool with block tables, ref counts, an LRU free list
and a hash-chain prefix cache. No reusable C++ KV manager exists, and this is the most valuable
part to learn and show ([memory-and-kv-cache](../research/domains/memory-and-kv-cache.md)
Recommendation, [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md)). A prefix-cache bug
gives fluent wrong output, so cache on/off A/B tests are required
([feasibility](../research/feasibility.md) risk 4).

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-K01 | **Device memory arena.** One KV allocation plus one workspace arena, made at start-up through `Device`. No device allocation on the per-token path (rule AR-09; zero-allocation target NFR-SC08) | Must | Allocation counter during decode reads zero after warm-up | M3 | [memory-and-kv-cache F8](../research/domains/memory-and-kv-cache.md), [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| FR-K02 | **Paged KV pool.** KV lives in fixed-size blocks. Each request has an append-only block table. Blocks need not be next to each other | Must | Same tokens as a contiguous-cache run (CPU FP32 exact); waste target NFR-P22 | M3 | [memory-and-kv-cache F2-F3](../research/domains/memory-and-kv-cache.md) |
| FR-K03 | **Block size is a setting.** Default 16. 16, 32 and 64 are benchmarked and the default is then chosen from the result (vLLM's default became 64 in v0.34.0) | Must | Benchmark report for 16/32/64 (with NFR-P22) | M3 | [memory-and-kv-cache F3](../research/domains/memory-and-kv-cache.md) |
| FR-K04 | **Pool sizing.** Blocks = (memory budget − weights − profiled worst-case workspace) ÷ bytes per block. The workspace is measured by a forward pass at the max tokens per step, not guessed. The printed estimate is NFR-SC09; formula accuracy is NFR-P23 | Must | Start-up log vs the formula on REF-T and REF-L | M3 | [memory-and-kv-cache F1, F9](../research/domains/memory-and-kv-cache.md) |
| FR-K05 | **Ref counts and sharing.** A block may be used by several requests. It returns to the free list only when its ref count is 0 | Must | Unit tests; block accounting invariant (NFR-M07) after every step | M3 | [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md), [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| FR-K06 | **Prefix cache (hash chain).** Each full block's key = hash(parent key, block tokens, extra keys). A 64-bit fast hash plus a **token compare on every hit**, so a collision is a miss, never wrong output. Tenant salt: NFR-S23 | Must | Shared-prefix test: outputs identical with the cache on and off; forced-collision test gives a miss. Speed target NFR-P18 | M3 | [memory-and-kv-cache F4](../research/domains/memory-and-kv-cache.md), [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| FR-K07 | **`PrefixIndex` interface.** The hash chain is the v1 implementation; a radix tree can replace it later without changing callers | Must | Unit tests run against the interface; a stub index passes them | M3 | [memory-and-kv-cache F4](../research/domains/memory-and-kv-cache.md), [sglang](../research/engines/sglang.md) |
| FR-K08 | **Eviction.** LRU over cached blocks with ref count 0. When a request finishes, its blocks go to the tail in reverse order, so a prefix's tail is evicted before its head | Must | Unit test of eviction order | M3 | [memory-and-kv-cache F5](../research/domains/memory-and-kv-cache.md), [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| FR-K09 | **Page-table format.** Block tables are passed to kernels as CSR int32 (`indptr`, `indices`, `last_page_len`), so our kernels and FlashInfer read the same tables | Must | Kernel tests feed the same CSR tables to own and FlashInfer paths (if S1 passes) | M3 | [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md), [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| FR-K10 | **Per-layer cache spec.** Each layer declares its cache kind: PagedKV, SlidingKV, Latent (MLA) or State (linear attention / Mamba). The pool sizes and indexes per kind. The enum and the PagedKV kind exist from the first model | Must (PagedKV); Should (SlidingKV) | PagedKV: every model test. SlidingKV: a sliding-window model matches HF, and blocks outside the window are freed | M1 (spec), M3 (PagedKV), M4 (SlidingKV) | [model-architectures](../research/domains/model-architectures.md), [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md) |
| FR-K11 | **int8 KV cache**, per-token-head symmetric scales, off by default. Runs on the T4 | Must | KL vs 16-bit KV reported; capacity gain NFR-P25; outputs within the quality limit | M4 | [memory-and-kv-cache F6](../research/domains/memory-and-kv-cache.md), [recommended-stack §4](../research/recommended-stack.md) |
| FR-K12 | **FP8 (E4M3) KV cache** on sm89+ (L4). Refused clearly on devices without FP8 (AR-05) | Should | As FR-K11, on REF-L | M4 | [memory-and-kv-cache F6](../research/domains/memory-and-kv-cache.md), [quantization-and-optimization](../research/domains/quantization-and-optimization.md) |
| FR-K13 | **CPU offload tier** (pinned host memory as a second KV tier). Pays off most on small GPUs such as the T4 | Later | Capacity and TTFT with and without the tier | after v1.0 | [memory-and-kv-cache F7](../research/domains/memory-and-kv-cache.md) |
| FR-K14 | **Block export/import hook** in the KV manager interface, for later offload and disaggregation. Designed, not built | Later | Interface review | after v1.0 | [scheduling-and-batching](../research/domains/scheduling-and-batching.md) Recommendation |
| FR-K15 | **Low-bit KV (2-bit, KIVI style)** | Later | KL and capacity report | after v1.0 | [memory-and-kv-cache F6](../research/domains/memory-and-kv-cache.md) |
| FR-K16 | **Radix-tree prefix index** (SGLang style), only if measurement shows the hash chain misses useful hits | Later | Hit-rate comparison on the shared-prefix workload | after v1.0 | [memory-and-kv-cache F4](../research/domains/memory-and-kv-cache.md), [sglang](../research/engines/sglang.md) |
| FR-K17 | **Lossy KV eviction** (H2O, StreamingLLM). Reason: changes outputs and breaks equality tests | Won't | Scope review | n/a | [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md) |
| FR-K18 | **Virtual-memory KV** (vAttention). Reason: CUDA-only; breaks the HIP and CPU paths | Won't | Scope review | n/a | [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md) |

Planning formula: KV bytes per token = 2 × layers × kv_heads × head_dim × bytes per value. Worked
examples are in [nfr.md §1](../nfr.md#worked-example-1-kv-cache-size). Owned elsewhere: the
memory estimate printed before load (NFR-SC09, NFR-R01), rejection of requests that can never
fit (NFR-SC13), KV metrics (NFR-M section 4).

## 8.4 Ops and kernels (FR-G)

The "split hybrid" from [D10](../decisions.md) and
[ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md): **reuse** what is compute-bound and
heavily tuned (GEMM, fast prefill attention); **build** what is memory-bound, serving-specific
and small (norms, RoPE, activations, KV writes, sampling, paged decode attention). We also build
because the owner wants to learn kernel work; the PRD says so openly. Every op sits behind one
ops registry, and every op has a CPU reference (AR-03). GPU kernels are written once in CUDA C++
and built for AMD with HIP (AR-07, [D12](../decisions.md)).

Spike S1 (Phase 0b) checks whether FlashInfer can be called from plain C++ on a T4. If it fails,
our own simple prefill kernel becomes the NVIDIA default and nothing else changes
([ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [feasibility](../research/feasibility.md) risk 3).

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-G01 | **Ops registry:** op × dtype × device capability → implementation (own, library or CPU reference), with a rank so the best supported entry wins. Chosen once at model load (load-time failure rule AR-04, NFR-R16) | Must | Unit test with a fake device whose caps hide an op: load fails naming op, dtype and device | M1 | [recommended-stack §6](../research/recommended-stack.md), [ADR-0005](../adr/0005-backend-abstraction.md) |
| FR-G02 | **CPU kernels:** a portable C++ version of every v1 op (runs on x86 and arm64), plus an AVX2 path for the hot ops on x86. FP32 compute; FP16/BF16 weights converted on load or on the fly | Must | Kernel test grid on Linux/Windows/macOS runners; CPU decode target NFR-P20 | M1 | [recommended-stack §6-7](../research/recommended-stack.md), [ADR-0008](../adr/0008-platform-support-tiers.md) |
| FR-G03 | **Faster x86 CPU path:** AVX-512 variant picked at start-up (NFR-SC31). The arm64 NEON path is owned by BC-20 (M4) | Should | Same outputs as the AVX2/portable path; speed reported | M4 | [recommended-stack §7](../research/recommended-stack.md), [deployment-and-environments](../research/domains/deployment-and-environments.md) |
| FR-G04 | **Dense GEMM is reused:** oneDNN or OpenBLAS on x86 CPU, cuBLAS(Lt) on NVIDIA, hipBLAS(Lt) on AMD, behind one GEMM op | Must | GEMM tests vs the CPU reference over a shape grid | M1 (CPU), M2 (CUDA) | [D10](../decisions.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [inference-fundamentals](../research/domains/inference-fundamentals.md) |
| FR-G05 | **Own memory-bound GPU kernels:** embedding, RMSNorm (and LayerNorm), QK-norm, RoPE (default, linear, llama3, yarn, partial rotary), SiLU-mul, residual add, KV write into paged blocks | Must | Kernel-vs-CPU grid (AR-03); `ulie bench` op mode reports % of measured bandwidth roofline | M2 | [recommended-stack §6](../research/recommended-stack.md), [model-architectures](../research/domains/model-architectures.md) |
| FR-G06 | **Own GPU sampler:** greedy, temperature, top-k, top-p, min-p and penalties on the device, in the FR-D03 order. Only token ids (and requested logprobs) are copied to the host | Must | Masks equal the CPU sampler exactly; chi-square test on GPU samples; copy size checked in the profile | M2 | [inference-fundamentals F6](../research/domains/inference-fundamentals.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| FR-G07 | **Own simple GPU attention** (causal prefill and decode, GQA) as the first correct GPU path on the T4 | Must | Kernel-vs-CPU grid; Qwen3-0.6B on T4 matches the CPU path within tolerance | M2 | [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [inference-fundamentals](../research/domains/inference-fundamentals.md) |
| FR-G08 | **Attention op interface:** `attention_prefill(PagedArgs)` and `attention_decode(PagedArgs)` over the CSR page table (FR-K09), so own and library kernels sit side by side per backend | Must | Both entries pass the same test grid | M3 | [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md) Recommendation |
| FR-G09 | **Own paged decode attention:** reads KV through the block table; GQA; FP16/BF16 KV. Works on CUDA and, from the same source, HIP | Must | Kernel-vs-CPU grid over block sizes 16/32/64, head dims and GQA ratios; % of bandwidth roofline reported | M3 | [memory-and-kv-cache F11](../research/domains/memory-and-kv-cache.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| FR-G10 | **Own simple paged prefill attention** (works on chunks that start after cached blocks). It is the fallback on every GPU and the NVIDIA default if S1 fails | Must | Kernel-vs-CPU grid; chunked prefill equals one-shot prefill (FR-S04) | M3 | [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md) |
| FR-G11 | **FlashInfer fast path on NVIDIA** for prefill (default) and decode, **only if spike S1 passes**. Pinned version | Should | Same test grid as own kernels; own-vs-FlashInfer speed published | M3 | [D10](../decisions.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [recommended-stack §6](../research/recommended-stack.md) |
| FR-G12 | **Own FlashAttention-style prefill** (tiled, online softmax, causal). A learning milestone, shipped as an option, never the default. It will very likely trail the libraries; that gap is published | Should | Kernel-vs-CPU grid; speed vs own simple kernel and FlashInfer; MFU per NFR-P11 | M4 | [D10](../decisions.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| FR-G13 | **Sliding-window attention** in the own prefill and decode kernels (window mask per layer, for SlidingKV) | Should | Sliding-window model matches HF | M4 | [model-architectures](../research/domains/model-architectures.md), [D14](../decisions.md) |
| FR-G14 | **KV quantization inside kernels:** int8 quantize fused into the KV write and dequantized inside attention; FP8 on sm89+ (FR-K11, FR-K12). No separate dequant pass | Must (int8); Should (FP8) | No extra dequant kernel in the profile; kernel-vs-CPU grid with int8 KV | M4 | [memory-and-kv-cache F6](../research/domains/memory-and-kv-cache.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| FR-G15 | **Fusions where measured** (for example residual + RMSNorm, RoPE + KV write). Each fusion's gain or miss is published (NFR-P19) | Should | Before/after step time in `ulie bench` | M4 | [quantization-and-optimization](../research/domains/quantization-and-optimization.md) |
| FR-G16 | **GGUF dequant + GEMV kernels on CPU** for the GGUF types of FR-M80. The bit-exact dequant rule is owned by FR-M81; this row owns the CPU kernels | Should | Kernel-vs-reference grid; KL vs F16 reported | M4 | [D15](../decisions.md), [llama-cpp](../research/engines/llama-cpp.md), [quantization-and-optimization](../research/domains/quantization-and-optimization.md) |
| FR-G17 | **Removed:** duplicate of FR-M83 (GGUF on GPU, Should, M4), which owns the rule | Removed | n/a | n/a | [section 7](model-support.md) FR-M83 |
| FR-G18 | **INT4 weight-only GEMM kernels** on NVIDIA: Marlin-style kernel (Apache-2.0) for batches, own dequant-GEMV for batch 1. Checkpoint support (GPTQ/AWQ) is owned by FR-M73; this row owns the kernels | Should | Kernel-vs-CPU grid; KL vs FP16 reported | M4 | [quantization-and-optimization](../research/domains/quantization-and-optimization.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| FR-G19 | **MoE expert compute** behind one op: naive gather/scatter first. Model support is FR-M08; the later grouped-GEMM kernel is FR-M10, which replaces the naive one without changing callers | Should | MoE op passes the kernel-vs-CPU grid; model-level test is FR-M08's | M4 | [model-architectures](../research/domains/model-architectures.md), [D14](../decisions.md) |
| FR-G20 | **Removed:** duplicate of BC-23 (MI300X kernel grid and golden outputs, Must, M5) and NFR-SC30 (ROCm compile-only CI from M2), which own the rule | Removed | n/a | n/a | [section 6](backends-and-compatibility.md) BC-23 |
| FR-G21 | **Own-vs-library results are a named deliverable:** own decode and prefill attention vs FlashInfer, own sampler vs FlashInfer sampler (if S1 passes), all with % of roofline | Must | Results report in `results/` per milestone | M3 | [quantization-and-optimization](../research/domains/quantization-and-optimization.md), [recommended-stack](../research/recommended-stack.md) "What we build ourselves" |
| FR-G22 | **Fast AMD attention** via CK FlashAttention or aiter (MIT) | Later | Same grid on MI300X | after v1.0 | [recommended-stack §6](../research/recommended-stack.md) |
| FR-G23 | **Own GEMM** with tensor / matrix cores, as a learning step benchmarked against cuBLAS | Later | % of cuBLAS on a shape grid | after v1.0 | [D10](../decisions.md), [inference-fundamentals](../research/domains/inference-fundamentals.md) |

## 8.5 Execution (FR-E)

How one step runs on one device. The model runner keeps a **persistent batch**: each request has
a fixed state row across steps, inputs are prepared on the device, and nothing syncs inside the
loop. vLLM rewrote its runner twice to cut host overhead, so this is designed in from the start
([vllm](../research/engines/vllm.md)).

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-E01 | **`StepPlan` → `Executor`.** Structural rule: AR-18 ([section 5](architecture.md)). The scheduler hands a plain-data plan to an executor that returns sampled tokens per sequence. `LocalExecutor` runs on one device; `FakeExecutor` backs the scheduler tests (FR-S13). Parallel seams are NFR-SC03 | Must | Plan round-trips through serialise/deserialise unchanged; both executors pass the same scheduler suite | M3 | [ADR-0017](../adr/0017-token-budget-step-scheduler.md), [distributed-inference](../research/domains/distributed-inference.md) |
| FR-E02 | **Persistent batch.** A fixed state row per request; one flat token batch with per-sequence lengths; mixed prefill chunks and decodes in one forward pass | Must | Mixed-step test: results equal running each request alone (CPU FP32 exact) | M3 | [vllm](../research/engines/vllm.md), [scheduling-and-batching](../research/domains/scheduling-and-batching.md) |
| FR-E03 | **One sync per step.** Inputs and block tables are built on the device; the only device-to-host copy per step is the sampled ids (and requested logprobs) | Must | Nsight/rocprof timeline shows one sync per step; copy-size counter | M2 | [vllm](../research/engines/vllm.md), [architecture §5](../architecture.md) |
| FR-E04 | **Compute precision per device:** FP32 on CPU (reference); FP16 on the T4 (no BF16 or FP8 compute); BF16 on sm80+ and MI300X; FP32 accumulation in reductions and softmax. Set from the model dtype and device, overridable by `--dtype`. No silent change (AR-05, NFR-R14) | Must | Test per dtype per device. The BF16-on-T4 refusal case is owned by BC-16 | M1 (FP32), M2 (FP16), M3 (BF16) | [recommended-stack §8](../research/recommended-stack.md), [ADR-0005](../adr/0005-backend-abstraction.md) |
| FR-E05 | **Warm-up before ready.** At start-up the engine runs a worst-case forward (this also measures the workspace, FR-K04) and any graph capture before reporting ready (NFR-M10) | Must | Start-up log shows warm-up done before `ready`; first request is not slower than steady state by more than the cold-start breakdown allows (NFR-P27) | M2 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [memory-and-kv-cache F9](../research/domains/memory-and-kv-cache.md) |
| FR-E06 | **GPU graphs for decode.** CUDA/HIP graphs captured per batch-size bucket; a batch is padded to the next bucket. Gain or miss published (NFR-P19; up to about 1.2× expected at batch 1) | Should | Same tokens with graphs on and off; step time at batch 1, 2, 4, 8 | M4 | [quantization-and-optimization §7](../research/domains/quantization-and-optimization.md), [recommended-stack §3](../research/recommended-stack.md) |
| FR-E07 | **Features do not change results.** Batching, paging, chunked prefill, prefix caching, preemption and graphs give the same output as the plain path: exact on CPU FP32, logprob-close (vLLM-style rule) on GPU | Must | Equivalence suite: each feature on vs off over the same prompts; CPU in CI, GPU per milestone | M3 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) |
| FR-E08 | **Removed:** only restated NFR-SC01 and NFR-SC02 (one model on one device per process; several GPUs through several processes), which own the rule | Removed | n/a | n/a | [nfr.md §6](../nfr.md#6-scalability-limits-and-portability) |
| FR-E09 | **Tensor parallelism** over NCCL/RCCL, first TP = 2 on Kaggle 2× T4. Target owned by NFR-SC05; the v1 seams and CPU TP = 2 test are NFR-SC03 and NFR-SC04 | Later | Planned check when scheduled | after v1.0 | [distributed-inference](../research/domains/distributed-inference.md) |
| FR-E10 | **Pipeline, expert and context parallelism; multi-node**. Reason: hardware outside budget (NFR-SC06) | Won't | Scope review | n/a | [distributed-inference](../research/domains/distributed-inference.md) |
| FR-E11 | **Whole-model delegate backends** (OpenVINO, QNN, TensorRT). Detail owned by BC-27. Reason: they bypass our KV manager and scheduler | Won't | Scope review | n/a | [ADR-0005](../adr/0005-backend-abstraction.md), [D13](../decisions.md) |
