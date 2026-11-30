# Continuous (iteration-level) batching

| Field | Value |
|---|---|
| Topic | Continuous batching: Orca, in-flight batching, token budgets, chunked prefill, Sarathi-Serve |
| Written | 2026-11-25 |
| For | ULIE owner (learning inference engineering) |
| Related ULIE docs | [ADR-0017](../../../adr/0017-token-budget-step-scheduler.md), [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md), [scheduling-and-batching](../../domains/scheduling-and-batching.md), [recommended-stack](../../recommended-stack.md) section 3, [architecture](../../../design-history/architecture.md) 4.3, [milestones](../../../design-history/milestones.md) (S3, E3.2) |
| Evidence rule | Claims carry a link and "(checked 2026-11-25)". "Unverified" means I could not confirm it in a primary source today. Numbers marked "estimate" are my own arithmetic |

## 1. Plain-English summary

- An LLM makes text one token per forward pass ("step"). A request needs hundreds of steps.
- **Static batching** groups requests and runs the group until the *longest* one is done. Short
  requests finish early and their seats sit empty. New requests wait outside.
- **Continuous batching** (Orca's "iteration-level scheduling") re-decides the batch **every step**.
  A finished request leaves at once. A new one joins at the next step.
- Modern engines give each step a **token budget** (vLLM `max_num_batched_tokens`, TensorRT-LLM
  `max_num_tokens`, LMDeploy `max_prefill_token_num`). Decodes cost 1 token each; prompts fill the rest.
- A long prompt that does not fit is cut into pieces over several steps: **chunked prefill**.
  Sarathi-Serve made this "stall-free": running decodes are never paused for a new prompt.
- The win: many more requests per GPU-second, and short requests are not stuck behind long ones.
- The cost: a scheduler that runs every step, a KV cache that can grow and shrink per request
  (paged KV), and kernels that take a "ragged" batch of mixed prompt chunks and decodes.
- ULIE already chose this design: one token budget per step, decode-first, chunked prefill,
  recompute preemption ([ADR-0017](../../../adr/0017-token-budget-step-scheduler.md)).

**Everyday analogy.** Static batching is a tour bus: it leaves full, and nobody gets on or off until
the last stop. Continuous batching is a city bus: at every stop some people get off and others get
on. The token budget is the number of seats. Chunked prefill is a large family boarding over
several stops, so the bus never waits at one stop for all of them.

## 2. The problem it solves

### 2.1 Decode is memory-bound, so batching is almost free

Each decode step reads **all** weights from memory but does very little maths per weight.

```
time per step  ~ max( weight_bytes / mem_bandwidth ,  FLOPs / compute_rate ) + KV_bytes / mem_bandwidth
```

For one request the first term dominates. Adding more requests to the same step re-uses the
same weight read. So throughput grows almost linearly with batch size until compute or KV reads
take over. Batching is the main lever for decode throughput.

### 2.2 Static batching wastes the batch

Output lengths differ a lot and are unknown in advance. Example (estimate): a static batch of 4
with output lengths 20, 50, 100 and 500 runs 500 steps. Seat-steps used = 20+50+100+500 = 670 out
of 4 x 500 = 2000. **Only 33.5% useful work.** New requests also wait for the whole batch: their
queueing delay is the longest request's run time.

### 2.3 Prompts and decodes fight each other

A prompt of 2,000 tokens is one huge compute-bound step. If an engine runs it as one step, every
running decode waits for it. Users see a "hiccup" in streaming. This is a **generation stall**,
and Sarathi-Serve's main target ([arXiv 2403.02310](https://arxiv.org/abs/2403.02310), checked 2026-11-25).

### 2.4 Numbers on a real setup (Qwen2.5-1.5B, FP16, Kaggle T4)

Model facts from [config.json](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/main/config.json)
(checked 2026-11-25): 28 layers, hidden 1536, 12 query heads, **2 KV heads**, head dim 128.
T4 datasheet figures used here (not re-checked today): 320 GB/s, 65 TFLOPS FP16 tensor.

| Quantity | Value (estimate) |
|---|---|
| Weights, FP16 (~1.54 B params) | ~3.09 GB |
| KV per token = 2 x 28 x 2 x 128 x 2 B | 28,672 B = 28 KiB |
| Memory floor of one decode step (3.09 GB / 320 GB/s) | ~9.7 ms |
| Ideal single-request decode | ~100 tokens/s |
| KV pool if ~10 GB is left for KV | ~350k tokens |
| Same batch of 32 decodes at 1k context, extra KV read | 0.94 GB, +2.9 ms |
| Ideal 32-request decode | 32 tokens per ~12.6 ms ~ 2,500 tokens/s |

Compare **Llama-3.1-8B** (32 layers, 8 KV heads, head dim 128): KV is 128 KiB per token, 4.6x more.
On a 24 GB L4 with ~16 GB of FP16 weights, ~6 GB of KV holds only ~46k tokens (estimate). There,
memory, not compute, limits the batch, which is why continuous batching and paged KV come together.

## 3. How it works, step by step

### 3.1 The engine loop

```
              +------------------- every step (~10-200 ms) -------------------+
              |                                                               |
 new requests v                                                               |
 ---> [ waiting queue ] --admit--> [ running set ] --> build flat batch --> forward pass
                ^                      |  ^                                    |
                |   preempt (recompute)|  | append 1 token (or a chunk)        |
                +----------------------+  +------------- sample ---------------+
                                          |
                                          +--> finished? free KV blocks, leave now
```

1. Take new messages (requests, cancels) from the front end.
2. **Schedule:** pick requests and a token count for each, under the step's token budget.
3. Allocate KV blocks for those tokens. If blocks run out, **preempt** a running request
   (free its blocks; recompute it later).
4. Build one flat, unpadded batch of all scheduled tokens ("ragged" batch).
5. Run the model once. Sample one new token for each request that reached the end of its prompt.
6. Stream tokens out. Requests that hit EOS, a stop string or `max_tokens` leave **this step**.
7. Repeat.

### 3.2 Selective batching (why mixing works at all)

Orca's insight: most ops (QKV projection, MLP, LM head) are per-token. They do not care which
request a token belongs to, so all tokens in the step are concatenated into one `[T, hidden]`
matrix and multiplied once. Only **attention** needs per-request structure (each token attends to
its own request's KV). Orca batched the matmuls and split attention per request
([Orca, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu), checked 2026-11-25).
Today's engines do the same with one varlen/paged attention kernel that reads a per-request
index (cu_seqlens + block table).

```
 step tokens:  [ r1:d | r2:d | r3:d | r4: p p p p p p p p | r5: p p p ]   T = 14
               decode decode decode   prefill chunk (8)      chunk (3)
 matmuls:      one GEMM over all 14 rows  (no padding)
 attention:    per request: r1..r3 read their paged KV; r4, r5 do causal attention over chunk + old KV
```

### 3.3 The token budget rule (vLLM V1 form)

vLLM V1 drops "prefill phase" and "decode phase". Each request has `num_computed_tokens` and
`num_tokens`. Each step gives it `num_new_tokens` so the first catches up with the second. The
step's output is a map `{request_id: num_new_tokens}`
([scheduler.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py), checked 2026-11-25).

```
budget B
for r in running (oldest first):            # decodes and unfinished prompts
    n = min(r.num_tokens - r.num_computed, long_prefill_cap, B)
    if not kv.allocate(r, n): preempt newest running request; retry or stop
    plan[r] = n;  B -= n
if nothing was preempted:
    for r in waiting (policy order) while B > 0 and len(running) < max_seqs:
        hit = prefix_cache.lookup(r)        # cached tokens are not recomputed
        n = min(r.num_tokens - hit, long_prefill_cap, B)
        if not kv.allocate(r, n): break
        plan[r] = n;  B -= n;  move r to running
```

Chunked prefill is not a separate feature here. It falls out of `min(..., B)`.

### 3.4 Step-time maths and a worked example (Qwen2.5-1.5B on T4)

Let `W` = weight bytes, `BW` = bandwidth, `N` = params, `F` = usable FLOP/s, `T` = tokens in the
step. Ignoring KV reads:

```
t_step(T) ~ max( W / BW ,  2 * N * T / F )
crossover T* = (W / BW) / (2N / F)          # below T*, extra tokens are nearly free
```

With `W = 3.09 GB`, `BW = 320 GB/s`, `N = 1.54e9`, and `F` = 50% of 65 TFLOPS = 32.5 TFLOPS
(assumed efficiency):

| T (tokens in step) | Memory term | Compute term | t_step (estimate) |
|---|---|---|---|
| 1 | 9.7 ms | 0.09 ms | ~9.7 ms |
| 32 | 9.7 ms | 3.0 ms | ~9.7 ms |
| ~102 (T*) | 9.7 ms | 9.7 ms | ~9.7 ms |
| 512 | 9.7 ms | 48.5 ms | ~49 ms |
| 2048 | 9.7 ms | 194 ms | ~194 ms |

**Lessons from the table.**
- Up to ~100 tokens per step cost about the same as 1. Fill that space with decodes and small chunks.
- A budget of 2048 filled with a prompt makes every running decode wait ~194 ms for its next
  token. A budget of 512 caps that stall at ~49 ms but the 2048-token prompt needs 4+ steps,
  so its time-to-first-token (TTFT) rises.
- That is the whole tuning story: **small budget = smooth streaming (low ITL); large budget =
  fast first token (low TTFT) and peak throughput.** vLLM's tuning guide says the same: ~2048 for
  inter-token latency, >8192 for throughput on large GPUs
  ([vLLM optimisation guide](https://docs.vllm.ai/en/latest/configuration/optimization.html), checked 2026-11-25).

**One scheduled step, by hand.** Budget `B = 512`, long-prefill cap 256. Running: 20 decodes.
Waiting (FCFS): A with a 3,000-token prompt, then B with a 200-token prompt.

| Step | Decodes | A | B | Used | Note |
|---|---|---|---|---|---|
| 1 | 20 | 256 (cap) | 200 | 476 | Cap stops A hogging the step; B gets in at once |
| 2 | 21 (B now decodes) | 256 | - | 277 | 235 tokens unused: nothing else waits |
| ... | ... | 256 each | - | ... | A finishes prefill after 12 steps (3000/256 = 11.7) |

Without the cap, step 1 would be 20 + 492 for A and B waits. With no chunking at all, A would
not fit in 512 and could not run (vLLM warns that with chunking off the budget must exceed
`max_model_len`, [optimisation guide](https://docs.vllm.ai/en/latest/configuration/optimization.html), checked 2026-11-25).

### 3.5 Chunked prefill correctness

Chunk k of a prompt attends to (a) all KV already written by chunks 0..k-1 and (b) itself,
causally. So the prefill kernel must read **paged KV plus the new chunk**. The result is exactly
the same maths as one big prefill (up to floating-point order). TensorRT-LLM requires paged
context FMHA for this and chunk sizes (except the last) that are a multiple of the KV block size
([TRT-LLM IFB docs](https://nvidia.github.io/TensorRT-LLM/features/paged-attention-ifb-scheduler.html), checked 2026-11-25).
Only the last chunk produces a sampled token; earlier chunks' logits are thrown away.

## 4. Key papers and history

| Year | Work | Idea |
|---|---|---|
| 2022 | **Orca** (Yu et al., OSDI 2022) | Iteration-level scheduling + selective batching. 36.9x throughput vs FasterTransformer at the same latency on GPT-3 175B ([USENIX](https://www.usenix.org/conference/osdi22/presentation/yu), checked 2026-11-25) |
| 2023 | HF TGI, Ray Serve, NVIDIA "in-flight batching" | Continuous batching ships in open-source servers. TGI is now in maintenance mode ([TGI README](https://github.com/huggingface/text-generation-inference), checked 2026-11-24 in the domain note) |
| 2023 | Anyscale benchmark blog | Up to 23x vs naive static batching (vLLM), ~8x for plain continuous batchers, OPT-13B on one A100 40 GB ([Anyscale](https://www.anyscale.com/blog/continuous-batching-llm-inference), checked 2026-11-25) |
| 2023 | **vLLM / PagedAttention** (Kwon et al., SOSP 2023) | Paged KV makes per-step join/leave cheap; recompute and swap preemption ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180), checked 2026-11-24 in the domain note) |
| 2023 | **SARATHI** (Agrawal et al.) | Chunked prefill + "piggyback" decodes on a prefill chunk. Up to 10x decode throughput, 1.33x end-to-end (LLaMA-13B, A6000) ([arXiv 2308.16369](https://arxiv.org/abs/2308.16369), checked 2026-11-25) |
| 2024 | **DeepSpeed-FastGen** "Dynamic SplitFuse" | Split long prompts and fuse short ones to keep step size steady. Claims up to 2.3x effective throughput vs vLLM ([arXiv 2401.08671](https://arxiv.org/abs/2401.08671), checked 2026-11-25; setup not verified) |
| 2024 | **Sarathi-Serve** (OSDI 2024) | Stall-free batching under a token budget. 2.6x capacity vs vLLM (Mistral-7B, 1 A100), up to 3.7x (Yi-34B, 2 A100), up to 5.6x (Falcon-180B, PP) ([USENIX](https://www.usenix.org/conference/osdi24/presentation/agrawal), checked 2026-11-25) |
| 2024 | DistServe, Splitwise | The other answer to prefill/decode interference: put them on different GPUs ([arXiv 2401.09670](https://arxiv.org/abs/2401.09670), [arXiv 2311.18677](https://arxiv.org/abs/2311.18677)) |
| 2025 | **vLLM V1** | One unified `{req: n}` scheduler; chunked prefill always on; swap removed ([V1 blog](https://vllm.ai/blog/2025-01-27-v1-alpha-release), checked 2026-11-24 in the domain note) |
| 2024-25 | SGLang overlap scheduler | Prepare step n+1 on CPU while step n runs on GPU ([SGLang v0.4 blog](https://lmsys.org/blog/2024-12-04-sglang-v0-4/)) |

## 5. How engines implement it

| Engine | Name | Budget knob (default) | Chunked prefill | Preemption | Source pointer |
|---|---|---|---|---|---|
| vLLM (V1) | Continuous batching | `max_num_batched_tokens` (code default 2048; per-context overrides in `EngineArgs`), `max_num_seqs` 128 | Always on; `long_prefill_token_threshold` cap | Recompute; victim = newest (FCFS) or lowest priority | [`v1/core/sched/scheduler.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py), [`config/scheduler.py`](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py) |
| SGLang | Continuous batching + radix cache | `--chunked-prefill-size` (None = auto; -1 off), `--max-prefill-tokens` 16384, `--max-running-requests` | Yes; mixed chunk optional | "Retraction" (recompute), tuned by `--schedule-conservativeness` 1.0 | [server args](https://docs.sglang.io/advanced_features/server_arguments.html), `managers/scheduler.py`, `schedule_policy.py` |
| TensorRT-LLM | **In-flight batching (IFB)** | `max_num_tokens` (8192 since v0.11), `max_batch_size` | "Chunked context"; needs paged context FMHA; chunk = multiple of block size | Capacity scheduler: `GUARANTEED_NO_EVICT` (default) or `MAX_UTILIZATION` | [IFB docs](https://nvidia.github.io/TensorRT-LLM/features/paged-attention-ifb-scheduler.html), [runtime flags](https://nvidia.github.io/TensorRT-LLM/latest/legacy/performance/performance-tuning-guide/useful-runtime-flags.html) |
| llama.cpp server | Continuous batching over **slots** | `-b` logical batch 2048, `-ub` physical 512; `-np` slots (auto) | Prompts processed in `-b`/`-ub` pieces | None; slot count fixes concurrency | [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) (`-cb` on by default) |
| LMDeploy | **Persistent batch** (TurboMind and PyTorch engines) | `max_prefill_token_num` 8192, `max_batch_size` (auto) | Yes (prefill split by `max_prefill_token_num`) | Unverified | [pipeline API](https://lmdeploy.readthedocs.io/en/latest/api/pipeline.html), [TurboMind config](https://lmdeploy.readthedocs.io/en/latest/inference/turbomind_config.html) |
| Sarathi-Serve | Stall-free batching | Fixed token budget per step | Core idea | (Research system) | [github.com/microsoft/sarathi-serve](https://github.com/microsoft/sarathi-serve) |
| Ollama | Uses llama.cpp runner | `OLLAMA_NUM_PARALLEL` (unverified default) | Inherited | None | Unverified today |

All checked 2026-11-25 unless marked.

**Key differences.**
- **Decode-first everywhere.** vLLM "batches all pending decode requests before scheduling any
  prefill" ([optimisation guide](https://docs.vllm.ai/en/latest/configuration/optimization.html)); TRT-LLM
  "prioritizes scheduling requests in generation phase first" ([IFB docs](https://nvidia.github.io/TensorRT-LLM/features/paged-attention-ifb-scheduler.html)) (checked 2026-11-25).
- **Admission style.** vLLM and SGLang admit optimistically and preempt when KV runs out.
  TRT-LLM's default reserves KV for a request's whole output, so it never pauses anyone but packs
  fewer requests. llama.cpp fixes the number of slots up front.
- **Packed layout.** TRT-LLM requires context (prefill) tokens before generation tokens in the
  packed input. vLLM orders its persistent batch rows; ULIE should pick one layout and document it.
- **Overlap.** SGLang and TRT-LLM overlap CPU scheduling with GPU work; vLLM has `async_scheduling`.
  This is a separate optimisation on top of continuous batching.

## 6. Hardware and model requirements and limits

| Need | Why | ULIE note |
|---|---|---|
| Unpadded (varlen) batching in every op | Mixed prompt chunks + decodes in one step | Flat token batch + CSR offsets (architecture 4.3) |
| Attention over paged KV for **both** decode and chunked prefill | Chunk k reads chunks 0..k-1 from cache | Own paged decode + simple paged prefill (E3.3); FlashInfer if S1 passes |
| Dynamic KV allocation | Requests join and leave every step | Paged block pool ([ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md)) |
| Fast host-side scheduler | It runs every 10-50 ms step; Python overhead forced vLLM rewrites | C++ engine thread; persistent batch |
| Works on CPU | Yes; llama.cpp does it by default | Fake runner + real CPU backend in CI |
| GPU arch | Nothing arch-specific in the scheduler | T4 has no BF16/FP8 compute: use FP16 |
| Model types | Any decoder-only model. Sliding window, MoE and hybrid models need extra rules (per-layer cache spec; Mamba state alignment is visible in vLLM's scheduler) | Llama-layout first (D14) |
| CUDA graphs | Shapes change every step; graphs are captured per batch-size bucket and usually only for pure-decode steps | Phase 2 end |

## 7. Measured gains, and when it does NOT help

| Claim | Conditions | Source |
|---|---|---|
| 36.9x throughput vs FasterTransformer at same latency | GPT-3 175B, Orca vs request-level batching | [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) |
| ~8x vs naive static (plain continuous batching); up to 23x with vLLM's paged KV | OPT-13B, 1x A100 40 GB, varying output lengths | [Anyscale](https://www.anyscale.com/blog/continuous-batching-llm-inference) |
| 2.6x / 3.7x / 5.6x serving capacity vs vLLM under tail-latency SLO | Mistral-7B 1x A100 / Yi-34B 2x A100 / Falcon-180B with PP | [Sarathi-Serve](https://arxiv.org/abs/2403.02310) |
| Up to 10x decode throughput, 1.33x end-to-end | LLaMA-13B on A6000, SARATHI | [arXiv 2308.16369](https://arxiv.org/abs/2308.16369) |
| ULIE's own target: >= 3x one-at-a-time throughput at 32 users | Fake runner (S3) and real GPU (M3 gate) | [milestones](../../../design-history/milestones.md) |

All checked 2026-11-25. Note: vLLM's baseline has since adopted chunked prefill, so Sarathi-Serve's
gap vs *today's* vLLM is smaller (unverified by a fresh benchmark).

**When it does not help (or hurts).**
- **One user at a time.** Nothing to batch. The scheduler adds a little overhead (ULIE target:
  single request no more than 5% slower, spike S3).
- **Equal output lengths.** Anyscale found static and naive continuous batching "about identical"
  when length variance is low ([Anyscale](https://www.anyscale.com/blog/continuous-batching-llm-inference), checked 2026-11-25).
- **Saturated server.** At high load there are few free seats; queueing dominates, and the latency
  advantage narrows (same source).
- **KV memory is the limit.** On Llama-3.1-8B on a 24 GB card, the batch is capped by KV tokens,
  not by the scheduler. Bigger budgets just cause preemption.
- **Chunking cost.** Each chunk re-reads all earlier KV of that prompt, and small chunks run below
  the GPU's compute sweet spot. Chunking raises TTFT for long prompts; TRT-LLM's docs say the cost
  is mainly TTFT for a few requests ([IFB docs](https://nvidia.github.io/TensorRT-LLM/features/paged-attention-ifb-scheduler.html), checked 2026-11-25).
- **Too-big budget.** TRT-LLM notes that past saturation a larger `max_num_tokens` can hurt both
  TTFT and end-to-end latency (same source).

## 8. Pitfalls and common bugs

| Pitfall | Symptom | Fix |
|---|---|---|
| Sampling from a non-final prefill chunk | Garbage first token | Only sample when `num_computed == prompt_len` after the step |
| Wrong position ids / RoPE offsets for chunk k | Output drifts after the first chunk | Position = `num_computed + i`; test chunked vs unchunked equality |
| Chunk boundary not aligned with block size | Half-filled blocks, wrong prefix-cache hashes | Align chunks to block size except the last (TRT-LLM rule) |
| Preempting the request you are scheduling, then continuing | Double free / use-after-free of blocks | vLLM stops placing that request; copy the rule |
| Admitting waiting requests in a step that preempted | Thrash: admit, preempt, admit | vLLM skips the waiting queue when anything was preempted |
| Starvation of long prompts | Long request never finishes under heavy chat load | FCFS order for waiting + long-prefill cap, not "shortest first" |
| Batch-dependent numerics | Same prompt gives different text at batch 1 vs 32 | Expected for GEMM order; test with logprob tolerance, greedy match target (NFR-P03) |
| Cancel during chunked prefill | Leaked blocks | Apply cancels at step boundary; check block invariant every step |
| Padding sneaks back in | Throughput far below roofline | Assert flat batch, no pad rows; count tokens per step in the trace |
| Host overhead per step | GPU idle between steps | Persistent batch, prepare inputs on device, later overlap scheduling |
| Recompute preemption on CPU | Huge slowdowns | "No-evict" admission mode default on CPU ([ADR-0017](../../../adr/0017-token-budget-step-scheduler.md)) |
| Budget smaller than `max_model_len` with chunking off | Startup crash or unservable requests | Validate config at load (vLLM warns about this) |

## 9. How ULIE should do it

**Decision already taken:** [ADR-0017](../../../adr/0017-token-budget-step-scheduler.md) (token-budget
step scheduler, one engine thread), on top of [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md)
(paged KV). Context: D9 (C++ core), D10 (own paged attention kernels, FlashInfer fast path),
D13 (CPU and T4 are Tier 1), D17 (`EngineChannel`, one engine thread), D20 (benchmark vs vLLM and
llama.cpp). This note adds no new decision; it explains and checks the existing one.

**Design sketch (C++).**

```cpp
struct SchedulerConfig {
  int max_num_batched_tokens = 2048;   // token budget per step (T4 default; tune per GPU)
  int max_num_seqs = 64;
  int long_prefill_cap = 512;          // 0 = off
  bool no_evict = false;               // default true on the CPU backend
};

struct ScheduledSeq { RequestId id; int num_new_tokens; /* chunk, 1, or k draft */ };
struct StepPlan { std::vector<ScheduledSeq> seqs; std::vector<RequestId> preempted, finished; };

StepPlan Scheduler::schedule() {        // runs on the engine thread only (AR-08)
  int budget = cfg.max_num_batched_tokens;
  StepPlan plan; bool preempted_any = false;
  for (auto& r : running_) {            // decode-first: running before waiting
    int n = std::min({r.remaining(), cap(), budget});
    while (n > 0 && !kv_.allocate(r, n)) {  // all-or-nothing recompute preemption
      auto& v = policy_.victim(running_);
      kv_.free(v); v.reset_to_waiting(); plan.preempted.push_back(v.id); preempted_any = true;
      if (&v == &r) { n = 0; }
    }
    if (n > 0) { plan.seqs.push_back({r.id, n}); budget -= n; }
  }
  if (!preempted_any) admit_waiting(plan, budget);  // prefix-cache lookup, then allocate
  return plan;                          // handed to Executor (LocalExecutor in v1)
}
```

**Milestones (from [plan/milestones.md](../../../design-history/milestones.md)).**

| When | What | Check |
|---|---|---|
| Phase 0b, spike **S3** (after E1.6) | Scheduler + paged KV on CPU with a tiny Llama model and a fake runner | Token-identical to HF; >= 3x at 32 requests; <= 5% slower at 1 |
| **M3 / E3.2** (v0.7) | Full scheduler: budget, decode-first, long-prefill cap, chunked prefill, recompute, no-evict, FCFS `Policy`, k-token seam, cancellation, trace replay | ADR-0017 "How we check it" table |
| M3 / E3.3 (v0.8) | Paged decode + simple paged prefill over chunks on GPU | Shared op test grid |
| M3 gate | Continuous batching speed-up vs one-at-a-time on T4 | >= 3x at 32 users |
| Later (E4.3, E6.6) | CUDA graphs per decode bucket; overlap scheduling; priorities with aging | Measured, not assumed |

**ULIE-specific advice.**
1. Make the budget, cap and max sequences **config keys** (D18), and log tokens-per-step in the
   step trace. The trace is the main debugging tool on a CPU-only laptop.
2. Start with T4 defaults of budget 2048 and cap 512. Write the sweep script (exercise 3) and
   publish the TTFT/ITL curve in the first report, compared with vLLM on the same T4.
3. Keep chunk sizes a multiple of the KV block size. This keeps prefix-cache hashing simple.
4. Test "chunked == unchunked" logits on CPU before any GPU rental (cheapest bug catch).
5. Do not copy vLLM's newest features (cache-aware admission, DP balancing). Copy the core loop.

## 10. Hands-on exercises

**E1. Simulate static vs continuous vs chunked (CPU, 30 minutes, pure Python).**
Use the step-time model from section 3.4. Outline:

```python
# sim.py  - python3 sim.py
import random
def t_step(T, W=3.09e9, BW=320e9, N=1.54e9, F=32.5e12):  # seconds, Qwen2.5-1.5B on T4 (estimate)
    return max(W/BW, 2*N*T/F)
random.seed(0)
reqs = [dict(arr=i*0.05, p=random.choice([100,300,3000]), o=random.randint(20,500)) for i in range(200)]
# 1) static: take groups of 16 in arrival order; each group runs prefill then max(o) decode steps
# 2) continuous, no chunking: each step = all running decodes + whole prompts of new arrivals
# 3) continuous + budget B (512, 2048) + cap: section 3.3 loop
# record per request: TTFT, mean ITL, finish time; print throughput and p50/p99
```
Expected: (2) and (3) beat (1) on throughput; (3) with B=512 has the lowest p99 ITL.

**E2. llama.cpp server on your CPU: slots on and off.**
```bash
# build once
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j6 --target llama-server
# a small GGUF (pick any Qwen2.5-0.5B-Instruct Q4_K_M file from Hugging Face)
./build/bin/llama-server -m qwen2.5-0.5b-instruct-q4_k_m.gguf -c 8192 -np 1 --port 8080   # run A
./build/bin/llama-server -m qwen2.5-0.5b-instruct-q4_k_m.gguf -c 8192 -np 8 --port 8080   # run B
```
Load it with 8 concurrent clients (Python `asyncio` + `httpx` posting to `/v1/chat/completions`,
`max_tokens` 128). Compare total tokens/s and per-request latency. With `-np 8` each slot gets
`-c / 8` context unless the unified KV buffer is on (check the startup log).

**E3. vLLM on a Kaggle T4: sweep the token budget.**
```bash
pip install vllm          # pin the version you test; check its T4 (sm75) support first (unverified today)
vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype half --max-model-len 8192 \
    --max-num-batched-tokens 512 --port 8000 &
vllm bench serve --model Qwen/Qwen2.5-1.5B-Instruct --dataset-name random \
    --random-input-len 2000 --random-output-len 200 --num-prompts 200 --request-rate 4
# repeat with --max-num-batched-tokens 2048 and 8192
```
Record TTFT, ITL (p50/p99) and output tokens/s. Plot ITL vs budget. Compare with section 3.4's estimate.

**E4. Read the real scheduler.** Open vLLM's
[`scheduler.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py).
Find `token_budget`, `long_prefill_token_threshold`, `_preempt_request` and the "no decoding
phase nor prefill phase" comment. Then redo the hand-worked table in 3.4 with budget 256 and
check each line against the code.

**E5. Chunked == unchunked (CPU, `transformers`).**
Load `Qwen/Qwen2.5-0.5B-Instruct` in FP32. Run a 600-token prompt in one forward pass, then in
chunks of 128 with `past_key_values` carried over and `position_ids` offset. Compare the last
token's logits (`torch.allclose(atol=1e-4)`). Then break it on purpose (forget the position
offset) and watch the difference. This is the core S3 correctness test in miniature.

## 11. Quiz

1. Why does adding a 2nd to 32nd decode request to a step cost almost no extra time on a T4 with Qwen2.5-1.5B?
2. A static batch has output lengths 10, 10, 10 and 400. What fraction of seat-steps is useful?
3. What does vLLM V1's scheduler output each step, and why does chunked prefill "fall out" of it?
4. You lower `max_num_batched_tokens` from 8192 to 512. What happens to ITL and to TTFT for long prompts?
5. Why must a chunked-prefill attention kernel read the paged KV cache?
6. Name two situations where continuous batching gives little or no gain.

<details>
<summary>Answers</summary>

1. Decode is memory-bound: each step reads ~3.09 GB of weights (~9.7 ms). Compute for 32 tokens is
   ~3 ms, below the memory time, so extra tokens reuse the same weight read (crossover ~100 tokens).
2. (10+10+10+400) / (4 x 400) = 430 / 1600 = about 27%.
3. A map `{request_id: num_new_tokens}`. Each request just catches `num_computed_tokens` up to its
   total; a long prompt is limited by the remaining budget, so it is split over steps automatically.
4. ITL falls (less prefill work delays each decode step). TTFT for long prompts rises (more steps
   to finish the prompt). Peak throughput may fall a little.
5. Chunk k's tokens must attend to all earlier prompt tokens, whose K and V were written to the
   cache by chunks 0..k-1 in earlier steps.
6. Any two of: a single user; equal output lengths; a fully saturated server; KV memory, not
   batching, is the limit.
</details>

## 12. Sources

All checked 2026-11-25 unless marked.

- Orca, OSDI 2022: https://www.usenix.org/conference/osdi22/presentation/yu
- SARATHI (chunked prefill, piggybacking): https://arxiv.org/abs/2308.16369
- Sarathi-Serve, OSDI 2024: https://www.usenix.org/conference/osdi24/presentation/agrawal , https://arxiv.org/abs/2403.02310 , code https://github.com/microsoft/sarathi-serve
- DeepSpeed-FastGen (Dynamic SplitFuse): https://arxiv.org/abs/2401.08671 (benchmark setup not verified)
- PagedAttention / vLLM, SOSP 2023: https://arxiv.org/abs/2309.06180 (checked 2026-11-24)
- DistServe: https://arxiv.org/abs/2401.09670 ; Splitwise: https://arxiv.org/abs/2311.18677 (checked 2026-11-24)
- Anyscale, "How continuous batching enables 23x throughput": https://www.anyscale.com/blog/continuous-batching-llm-inference
- vLLM V1 scheduler source: https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py
- vLLM scheduler config: https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py (checked 2026-11-24)
- vLLM optimisation and tuning guide: https://docs.vllm.ai/en/latest/configuration/optimization.html
- vLLM V1 blog: https://vllm.ai/blog/2025-01-27-v1-alpha-release (checked 2026-11-24)
- SGLang server arguments: https://docs.sglang.io/advanced_features/server_arguments.html
- SGLang v0.4 blog (overlap scheduler): https://lmsys.org/blog/2024-12-04-sglang-v0-4/ (checked 2026-11-24)
- TensorRT-LLM, Paged Attention, IFB and Request Scheduling: https://nvidia.github.io/TensorRT-LLM/features/paged-attention-ifb-scheduler.html
- TensorRT-LLM runtime flags (capacity scheduler): https://nvidia.github.io/TensorRT-LLM/latest/legacy/performance/performance-tuning-guide/useful-runtime-flags.html (checked 2026-11-24)
- llama.cpp server README: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- LMDeploy pipeline API (engine configs): https://lmdeploy.readthedocs.io/en/latest/api/pipeline.html ; TurboMind config: https://lmdeploy.readthedocs.io/en/latest/inference/turbomind_config.html
- Qwen2.5-1.5B-Instruct config: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/main/config.json
- HF TGI README (maintenance mode): https://github.com/huggingface/text-generation-inference (checked 2026-11-24)
- ULIE: ../../domains/scheduling-and-batching.md, ../../../adr/0017-token-budget-step-scheduler.md, ../../../plan/milestones.md
