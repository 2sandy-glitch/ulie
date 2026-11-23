# Domain 6: Scheduling and batching

**Priority:** Critical · **Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Feeds PRD sections:** Functional (scheduling); Architecture; Reliability

Scope as given: [brief.md, domain 6](../brief.md). This note holds the analysis.

## Plain-English summary
- **The scheduler decides, every step, which requests run and how many tokens each one gets.** It is the "brain" between the API and the GPU. Almost every serving feature (batching, chunked prefill, preemption, priority, cancellation, speculative decoding) lives in it.
- **Continuous batching is the standard.** Requests join and leave the batch at every step (Orca, 2022). Static and timed "dynamic" batching waste GPU time on LLMs because outputs have very different lengths.
- **The modern design is simple: one token budget per step.** vLLM V1 has no separate "prefill phase" and "decode phase". Each request just needs N more tokens computed; the scheduler hands out a fixed token budget (default 2048 in the code). Chunked prefill falls out of this for free.
- **When memory runs out, throw away a request's KV cache and recompute it later.** vLLM V1 removed swap-to-CPU; recompute is the default. The original vLLM paper found recompute is never more than 20% slower than swap, and it is far simpler.
- **Overload must be handled at the door.** A bounded waiting queue, a clear "busy" error with `Retry-After`, and cancellation that frees memory within one step.
- **Disaggregated prefill/decode and speculative decoding are later features.** Disaggregation needs 2+ GPUs and fast KV transfer, and vLLM's own docs say it does not improve throughput. Speculative decoding helps latency at low load; the scheduler should be designed to allow it, but it should not be built in v1.
- **There is no scheduler library to reuse.** Every engine writes its own. That is good news for this project: the scheduler is pure CPU logic, testable on the owner's laptop with a fake model, and it is one of the best "show real engineering depth" parts of an inference engine.
- **Recommendation:** build a vLLM-V1-style scheduler in the engine core, with a pluggable policy (FCFS first, priority later) and a narrow interface to the KV cache manager. High confidence.

## Questions to answer
- Static vs dynamic vs continuous batching; why continuous wins
- Chunked prefill and token budgets (Sarathi-Serve)
- Priority, fairness, starvation prevention, backpressure
- Preemption under memory pressure: recompute vs swap
- Cancellation and batch formation timeouts
- Disaggregated prefill/decode and speculative decoding: v1 or later?
- How do vLLM V1 and SGLang schedulers actually work today?
- What can be reused, what must be built, and what can be tested without a GPU?

## Sources
Papers (primary):
- Orca, iteration-level scheduling, OSDI 2022: https://www.usenix.org/conference/osdi22/presentation/yu
- vLLM / PagedAttention, SOSP 2023: https://arxiv.org/abs/2309.06180
- Sarathi-Serve, chunked prefill, OSDI 2024: https://www.usenix.org/conference/osdi24/presentation/agrawal (arXiv https://arxiv.org/abs/2403.02310)
- DistServe, disaggregation, OSDI 2024: https://arxiv.org/abs/2401.09670
- Splitwise, phase splitting: https://arxiv.org/abs/2311.18677
- Fairness in Serving LLMs (Virtual Token Counter), OSDI 2024: https://www.usenix.org/conference/osdi24/presentation/sheng (arXiv https://arxiv.org/abs/2401.00588)
- Llumnix, cross-instance rescheduling, OSDI 2024: https://www.usenix.org/conference/osdi24/presentation/sun-biao
- Speculative decoding (Leviathan et al.), ICML 2023: https://arxiv.org/abs/2211.17192
- EAGLE-3: https://arxiv.org/abs/2503.01840

Engine docs and source (primary):
- vLLM releases: https://github.com/vllm-project/vllm/releases
- vLLM V1 user guide: https://docs.vllm.ai/en/latest/usage/v1_guide.html
- vLLM optimisation and tuning: https://docs.vllm.ai/en/latest/configuration/optimization.html
- vLLM scheduler source: https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py
- vLLM scheduler config: https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py
- vLLM V1 design blog (Jan 2025): https://vllm.ai/blog/2025-01-27-v1-alpha-release
- vLLM disaggregated prefill: https://docs.vllm.ai/en/latest/features/disagg_prefill.html
- vLLM speculative decoding: https://docs.vllm.ai/en/latest/features/speculative_decoding/
- SGLang releases: https://github.com/sgl-project/sglang/releases
- SGLang server arguments: https://docs.sglang.io/advanced_features/server_arguments.html
- SGLang schedule policy source: https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_policy.py
- SGLang scheduler source: https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py
- SGLang v0.4 blog (zero-overhead scheduler): https://lmsys.org/blog/2024-12-04-sglang-v0-4/
- SGLang simulator: https://docs.sglang.io/docs/advanced_features/sglang_simulator
- TensorRT-LLM runtime options (scheduler policies): https://nvidia.github.io/TensorRT-LLM/latest/legacy/performance/performance-tuning-guide/useful-runtime-flags.html
- llama.cpp server README: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- TGI README (maintenance-mode notice): https://github.com/huggingface/text-generation-inference

## Findings

### F1. Batching styles: why continuous batching wins
| Style | How it works | Problem for LLMs | Who uses it |
|---|---|---|---|
| Static | Collect a fixed batch, run it to the end | Short requests wait for the longest one; new requests wait for the whole batch | Old FasterTransformer-style serving; TRT-LLM keeps `STATIC_BATCH` only as legacy |
| Dynamic (timed) | Wait up to T ms or N requests, then run the batch | Same "wait for the longest" problem once the batch runs; adds the wait T to latency | Classic model servers for fixed-size models (e.g. Triton Inference Server dynamic batcher, unverified for current version) |
| Continuous (iteration-level) | Re-decide the batch at **every model step**; finished requests leave, new ones join | Needs a KV cache that can grow per request (paged KV) and kernels that handle ragged batches | vLLM, SGLang, TRT-LLM ("in-flight batching"), llama.cpp server, TGI |

- Orca introduced "iteration-level scheduling" and "selective batching" (batch the matrix multiplies, handle attention per request). It reported 36.9× throughput over FasterTransformer at the same latency on GPT-3 175B. Source: [Orca, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu) (checked 2026-11-24).
- llama.cpp's server has continuous batching **on by default** (`-cb`), with `-np` slots defaulting to auto. Source: [llama.cpp server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) (checked 2026-11-24). So continuous batching works on CPU too, not only GPU.
- **Batch formation timeouts** matter only for static/dynamic batching. In continuous batching the loop runs whenever there is any work, so there is no "wait to fill the batch" timer. What does matter are *request* timeouts (max queue time, max total time) and the server read/write timeout (llama.cpp: `--timeout`, default 3600 s; same source).

### F2. The token budget and chunked prefill
- **Prefill is compute-bound, decode is memory-bound.** Mixing them in one step uses the GPU better, but a long prefill in the batch makes every decoding user wait (a latency spike).
- **Sarathi-Serve** splits long prompts into near-equal chunks and builds "stall-free" batches: ongoing decodes are never paused; new prefill chunks fill the rest of a fixed per-step token budget. Reported serving capacity vs vLLM: 2.6× (Mistral-7B, one A100), up to 3.7× (Yi-34B, two A100), up to 5.6× (Falcon-180B with pipeline parallelism). Source: [arXiv 2403.02310](https://arxiv.org/abs/2403.02310), published at [OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal) (checked 2026-11-24).
- **The knob is the token budget** (`max_num_batched_tokens` in vLLM). vLLM's tuning guide: smaller (e.g. 2048) favours inter-token latency; larger favours time-to-first-token; for throughput it suggests > 8192 on large GPUs. Source: [vLLM optimisation guide](https://docs.vllm.ai/en/latest/configuration/optimization.html) (checked 2026-11-24).
- vLLM code defaults (used when the engine does not override them): `DEFAULT_MAX_NUM_BATCHED_TOKENS = 2048`, `DEFAULT_MAX_NUM_SEQS = 128`, `enable_chunked_prefill = True`, `long_prefill_token_threshold = 0` (off), `policy = "fcfs"`. Source: [vllm/config/scheduler.py](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py) (checked 2026-11-24). The docstring says real defaults are set per usage context in `EngineArgs`, so served defaults may differ (unverified per GPU).
- **Long-prefill cap:** vLLM's `long_prefill_token_threshold` stops one huge prompt from taking the whole budget when other requests are waiting (same source, plus the scheduler source).
- **Kernel requirement:** chunked prefill needs a prefill attention kernel that reads the already-computed part of the prompt from the paged KV cache. The draft PRD's FR-G2 already says this.

### F3. How the vLLM V1 scheduler works (v0.34.0, released 16 Nov 2026)
Version source: [vLLM releases](https://github.com/vllm-project/vllm/releases) (checked 2026-11-24).

**Core idea.** From the source comment: there is no "decoding phase" nor "prefill phase". Each request has `num_computed_tokens` and a total token count; each step gives it some tokens so the first catches up with the second. The step's decision is a dict `{request_id: num_tokens}`. Chunked prefill, prefix caching and speculative decoding all fit this one model. Sources: [scheduler.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py), [V1 guide](https://docs.vllm.ai/en/latest/usage/v1_guide.html), [V1 blog](https://vllm.ai/blog/2025-01-27-v1-alpha-release) (checked 2026-11-24).

**One step of `schedule()`:**
1. Start with `token_budget = max_num_batched_tokens`.
2. **Running requests first** (these include decodes and partly-done prefills). For each: compute tokens needed, cap by long-prefill threshold, budget and `max_model_len`; ask the KV manager to `allocate_slots`.
3. **If allocation fails, preempt.** FCFS: pop the *last* running request. Priority mode: pick the worst `(priority, arrival_time)`. The victim's KV blocks are freed, `num_computed_tokens` resets to 0, status becomes `PREEMPTED`, and it goes to the **front** of the waiting queue. Retry allocation.
4. **Waiting requests next**, only if nothing was preempted this step. Admission checks the running-slot limit (`max_num_seqs`), LoRA limits, prefix-cache hits, and remaining budget; a prompt that does not fit is chunked.
5. Build `SchedulerOutput` (new requests, cached-request diffs, block tables, encoder inputs, draft tokens), then advance counters.

**Other facts:**
- **Swap is gone.** "vLLM V1 no longer requires KV cache swapping to handle request preemptions." Default preemption mode is recompute. Sources: [V1 guide](https://docs.vllm.ai/en/latest/usage/v1_guide.html), [optimisation guide](https://docs.vllm.ai/en/latest/configuration/optimization.html) (checked 2026-11-24). CPU offload still exists as a *KV connector* (`OffloadingConnector`), not as part of preemption ([disagg docs](https://docs.vllm.ai/en/latest/features/disagg_prefill.html), checked 2026-11-24).
- **Priority:** `--scheduling-policy fcfs|priority`; lower value runs first, arrival time breaks ties ([config source](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py), checked 2026-11-24). No aging (anti-starvation) mechanism was found in the docs (unverified in source).
- **Strict FCFS is relaxed on purpose:** if a request cannot get tokens this step, later ones may still run (code comment in scheduler.py).
- **Pluggable:** `--scheduler-cls` takes a class path; the default is `vllm.v1.core.sched.scheduler.Scheduler` ([engine args](https://docs.vllm.ai/en/latest/configuration/engine_args.html), checked 2026-11-24).
- **Async scheduling:** `async_scheduling: bool | None = None`, "If set to False, disable async scheduling"; it "helps to avoid gaps in GPU utilization" ([config source](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py), checked 2026-11-24). The `None` default reads as "on where supported", but I could not find a release note that says so (unverified). In older releases (around v0.10, 2025) it was opt-in and did not support all features (secondary forum source, unverified).
- **Process split:** V1 runs the scheduler + model executor in an isolated `EngineCore` busy loop; tokenisation, detokenisation and streaming run elsewhere so CPU work overlaps the GPU. V1 also keeps a "persistent batch" and applies only diffs each step to cut CPU overhead ([V1 blog](https://vllm.ai/blog/2025-01-27-v1-alpha-release), checked 2026-11-24).
- **Latest additions:** v0.34.0 adds opt-in "cache-aware admission" ordering; v0.33.0 stopped reserving draft slots in the token budget for some speculative methods ([releases](https://github.com/vllm-project/vllm/releases), checked 2026-11-24). The scheduler is still evolving fast; copy the core idea, not every feature.
- **Model coupling:** the scheduler has special cases for Mamba block alignment and multimodal encoder budgets (scheduler.py). Hybrid models are where "model agnostic" leaks into scheduling.

### F4. How the SGLang scheduler works (v0.5.23, released 2 Nov 2026)
Version source: [SGLang releases](https://github.com/sgl-project/sglang/releases) (checked 2026-11-24).

| Aspect | SGLang | vLLM V1 |
|---|---|---|
| Step order | **Prefill first**: if a new prefill batch can be formed, run it; else run decode ("Run prefill first if possible" in `get_next_batch_to_run`) | **Running (decode) first**, then admit prefills into the leftover budget |
| Mixing prefill + decode | Off by default (`--enable-mixed-chunk`, default False) | Always mixed under one budget |
| Policies | `fcfs` (default), `lpm`, `dfs-weight`, `lof`, `random`, `priority`, `routing-key`, `uniboost` | `fcfs`, `priority` |
| Prefix cache | Radix tree; policy can sort waiting requests by longest prefix match (LPM) | Hash-based block prefix cache |
| Prefill budget | `--max-prefill-tokens` default 16384; `--chunked-prefill-size` (None = auto, -1 = off) | `max_num_batched_tokens` |
| CPU/GPU overlap | "Zero-overhead" overlap scheduler, on by default (`--disable-overlap-schedule`) | Async scheduling (see F3) |
| Queue limit | `--max-queued-requests`; when full, the new request is rejected ("The request queue is full"), or with priority on, a lower-priority queued request is evicted | No built-in waiting-queue cap found (unverified) |
| Priority preemption | `--enable-priority-scheduling`, preemption threshold default 10 priority points | Priority-based victim choice |

Sources: [server arguments](https://docs.sglang.io/advanced_features/server_arguments.html), [schedule_policy.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_policy.py), [scheduler.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py) (all checked 2026-11-24).

More detail:
- **LPM is expensive.** It falls back to FCFS when the waiting queue exceeds `WAITING_QUEUE_PREFIX_MATCH_MAX = 128` ("Turn off the expensive prefix matching and sorting when the #queue is large"). There is also "in-batch prefix caching": of several waiting requests that share an uncached prefix, only one runs first so the prefix is computed once (schedule_policy.py, checked 2026-11-24).
- **Admission budgets** (`PrefillAdder`): a KV-memory budget (`rem_total_tokens`) and compute budgets (`rem_input_tokens`, `rem_chunk_tokens`). For running requests it reserves an *estimate* of future tokens: `min(remaining max_new_tokens, clip) × new_token_ratio`. This is an optimistic guess that most requests stop early at EOS (same source). The exact ratio values were not found in the fetched code (unverified).
- **Retraction** (SGLang's word for preemption): a retracted request frees its KV, resets its prefix state, increments `retraction_count`, and is recomputed later. An optional path copies KV to CPU (`offload_kv_cache`). Requests that cannot be rebuilt (some multimodal / embedding inputs, beam groups) are aborted with HTTP 503 instead. Source: [schedule_batch.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_batch.py) (checked 2026-11-24).
- **Abort during chunked prefill** is recorded and applied at the top of the next step, before the next chunk launches (scheduler.py, checked 2026-11-24).
- **Overlap scheduler:** "The scheduler runs one batch ahead and prepares all the metadata required for the next batch." Reported ~1.1× throughput over SGLang v0.3; biggest gains for small models. Cost: one extra decode step of lag. Sources: [SGLang v0.4 blog](https://lmsys.org/blog/2024-12-04-sglang-v0-4/); TRT-LLM copies the idea ([TRT-LLM overlap scheduler](https://nvidia.github.io/TensorRT-LLM/1.2.0/features/overlap-scheduler.html)) (checked 2026-11-24).
- **Simulator:** SGLang ships a simulator that runs the *real* scheduler and radix cache with a latency predictor instead of a GPU, configured CPU-only (`SGLANG_USE_CPU_ENGINE=1`); docs list validation on v0.5.16–v0.5.18 and main. Source: [SGLang simulator docs](https://docs.sglang.io/docs/advanced_features/sglang_simulator) (checked 2026-11-24). This proves the pattern "test the scheduler without a GPU" is used by production teams.

### F5. Other engines, briefly
- **TensorRT-LLM:** "capacity scheduler" policies `GUARANTEED_NO_EVICT` (default: reserve enough KV for a request's full output so it is never paused), `MAX_UTILIZATION` (pack as many as possible, may pause requests), `STATIC_BATCH` (legacy). Source: [TRT-LLM runtime options](https://nvidia.github.io/TensorRT-LLM/latest/legacy/performance/performance-tuning-guide/useful-runtime-flags.html) (checked 2026-11-24). This is a useful design choice to copy: a "no-evict" admission mode trades throughput for predictable latency.
- **llama.cpp server:** fixed number of slots (`-np`), continuous batching on, logical batch 2048 / physical micro-batch 512 tokens, prompt cache on by default, unified KV buffer when slots are auto (README, checked 2026-11-24). Simpler than vLLM: slots instead of a token budget scheduler.
- **TGI:** now in maintenance mode, minor fixes only (README notice, checked 2026-11-24). Not worth studying further as a scheduling reference.

### F6. Preemption: recompute vs swap
| | Recompute | Swap to CPU |
|---|---|---|
| How | Drop the KV blocks; later re-run prompt + generated tokens as one prefill | Copy KV blocks to host RAM; copy back later |
| Cost | GPU compute (one prefill, fast because it is parallel) | PCIe bandwidth; many small copies are slow |
| Code | Tiny: free blocks, reset a counter, re-queue | CPU block allocator, copy streams, bookkeeping, a second memory pool |
| Evidence | vLLM paper: recompute overhead "never higher than 20% of swapping's latency"; recompute better for small blocks, swap better for large blocks; similar for block sizes 16–64 | Same |
| Today | Default in vLLM V1 (swap removed) and SGLang | Optional KV offload paths only |

Source for the evidence row: [PagedAttention paper, §4.5 and §7.3](https://arxiv.org/abs/2309.06180) (checked 2026-11-24). The paper also defines the rules still used today: **all-or-nothing** eviction (free all of a sequence's blocks or none), and FCFS with "latest requests are preempted first".

**Caveat for this project:** on a CPU backend, recompute is expensive (CPU prefill is slow) while "swap" is free (the KV is already in RAM). So on CPU the right answer is "don't preempt; admit conservatively" (TRT-LLM's no-evict style). This is a real portability point the PRD should state.

### F7. Priority, fairness and starvation
- **FCFS + preempt-latest is starvation-free** for a single class: the oldest request is never the victim, so it always makes progress (vLLM paper §4.5).
- **Priority classes add starvation risk.** A steady stream of high-priority work can starve low priority forever. vLLM's docs describe no aging; SGLang uses a minimum priority gap (default 10) before preempting (F3, F4). A small "aging" rule (raise priority with waiting time) or a max-wait bound fixes this; it is cheap to add.
- **Per-client fairness:** the Virtual Token Counter (VTC) counts served input+output tokens per client and serves the client with the least service, with a proven 2× bound on the service gap between two backlogged clients. It works on top of continuous batching. Source: [Sheng et al., OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/sheng) (checked 2026-11-24). It is a small, well-defined algorithm: a good later portfolio feature, not a v1 need.
- **Output length is unknown in advance**, so shortest-job-first is only possible with predictions (e.g. FastServe, https://arxiv.org/abs/2305.05920, not re-checked). Not worth it for v1.

### F8. Backpressure, limits and cancellation
- **Limits that every engine has:** max running sequences (`max_num_seqs`, `--max-running-requests`, `-np`), max tokens per step, max model length. SGLang adds a waiting-queue cap (F4).
- **What to return when full:** SGLang rejects with "service unavailable" style aborts when the queue is full (scheduler.py, F4). Plain HTTP meaning: **503 + `Retry-After`** = "the server is overloaded"; **429** = "you, this client, sent too many". The draft PRD uses 429 for a full queue (FR-S5); that is arguable either way, but 503 matches SGLang and lets a load balancer retry elsewhere.
- **Count tokens, not only requests.** A queue cap of N requests still lets N huge prompts in. Cap the queue by total pending prompt tokens too (my recommendation; not seen as a separate flag in vLLM or SGLang, unverified).
- **Cancellation:** both engines remove an aborted request at a step boundary and free its blocks; SGLang defers an abort during chunked prefill to the next step (F4). With async/overlap scheduling there is one in-flight step whose output must be thrown away (vLLM marks it "stale" on preemption, scheduler.py).
- **Client disconnect detection** belongs in the API layer; the scheduler only needs `abort(request_id)` to be safe at any time.

### F9. Disaggregated prefill/decode
- **Idea:** run prefill and decode on different GPUs (or nodes), move the KV cache between them. Each pool is sized and parallelised for its phase.
- **Evidence:** DistServe reports 7.4× more requests or 12.6× tighter SLO within latency targets for > 90% of requests ([arXiv 2401.09670](https://arxiv.org/abs/2401.09670)). Splitwise reports 1.4× throughput at 20% lower cost, or 2.35× throughput at the same cost and power ([arXiv 2311.18677](https://arxiv.org/abs/2311.18677)) (checked 2026-11-24).
- **vLLM's own view:** experimental; "Disaggregated prefill DOES NOT improve throughput"; it is for controlling tail inter-token latency and tuning TTFT and ITL separately. Nine KV connector types (NIXL, Mooncake, LMCache, ...) ([vLLM docs](https://docs.vllm.ai/en/latest/features/disagg_prefill.html), checked 2026-11-24).
- **SGLang:** `--disaggregation-mode prefill|decode`, transfer backend default `mooncake` (also `nixl`, `mooncake_tcp`, ...) ([server args](https://docs.sglang.io/advanced_features/server_arguments.html), checked 2026-11-24).
- **For this project:** needs at least 2 GPUs and a KV transfer layer (RDMA in practice). A free T4 cannot do it. Chunked prefill gives most of the latency benefit on one GPU. **Later / Won't for v1.** The one cheap thing to do now: keep "export/import a request's KV blocks" possible in the KV manager interface.

### F10. Speculative decoding
- **Idea:** a cheap drafter proposes k tokens; the big model verifies them in one forward pass; the output distribution is unchanged with standard rejection sampling. 2–3× on T5-XXL in the original paper ([Leviathan et al., ICML 2023](https://arxiv.org/abs/2211.17192)). EAGLE-3 reports up to 6.5× speedup and 1.38× throughput in SGLang at batch 64 ([arXiv 2503.01840](https://arxiv.org/abs/2503.01840)) (checked 2026-11-24).
- **When it helps:** vLLM says it targets "medium-to-low QPS, memory-bound workloads"; n-gram and suffix methods give smaller gains "without increasing workload during peak traffic" ([vLLM spec decode docs](https://docs.vllm.ai/en/latest/features/speculative_decoding/), checked 2026-11-24).
- **vLLM methods today:** EAGLE (incl. EAGLE3), MTP, draft model, n-gram, suffix decoding, DFlash and others (same source). SGLang: `EAGLE`, `EAGLE3`, `NEXTN`, `STANDALONE`, `NGRAM` ([server args](https://docs.sglang.io/advanced_features/server_arguments.html), checked 2026-11-24).
- **What it asks of the scheduler:** a decode request may need 1 + k tokens per step; the budget and KV allocation must include draft slots; rejected tokens must be rolled back (decrease `num_computed_tokens`, free tail slots). vLLM V1's "num tokens per request" model handles this without special phases (F3).
- **For this project:** design the scheduler so a request can take more than one token per decode step (cheap to do now, painful to retrofit). Build **n-gram (prompt lookup)** speculation first, later: no second model, no training, exercises the whole verify/rollback path. Model-based drafters (EAGLE) are a large extra project.

### F11. CPU overhead and async scheduling
- Both vLLM and SGLang found that **CPU time between GPU steps** (scheduling, building inputs, detokenising) leaves the GPU idle, especially for small models. Fixes: separate processes for tokenise/detokenise, persistent batch with diffs, and running the scheduler one step ahead of the GPU (F3, F4).
- In C++ the scheduler itself is much cheaper than in Python, but input building and host-to-device copies still cost time. Async scheduling is a good **measured** optimisation for later: profile first (NVTX ranges, PRD FR-O4), then overlap. It adds a one-step lag to stop checks and cancellation.

## Options

### Option A: Reuse a whole engine's scheduler (e.g. run vLLM/SGLang as the backend)
- Effort: low to start, high to integrate (Python, CUDA-only paths, huge dependency).
- Performance: excellent.
- Portability: tied to that engine's hardware support.
- Learning value: very low; defeats the project's purpose. There is **no standalone scheduler library** to reuse; schedulers are tightly bound to each engine's KV manager and model runner.

### Option B: Slot-based scheduler (llama.cpp style)
- Fixed N slots; each slot is one request; batch = all active slots; prompts processed in micro-batches.
- Effort: low. Performance: fine for few users and CPU. Portability: excellent.
- Learning value: medium. Weak on long-prompt interference, preemption and memory-aware admission. Does not show the techniques employers ask about (token budgets, chunked prefill, paged KV preemption).

### Option C: Phase-separated scheduler (vLLM V0 / SGLang style)
- Separate prefill and decode batches; prefill-first or decode-first rule; chunked prefill as an extra mode.
- Effort: medium. Performance: good; SGLang shows it is competitive (with mixed chunk optional).
- Learning value: high, but more special cases (two batch types, two code paths, mixing as an add-on).

### Option D: Unified token-budget scheduler (vLLM V1 style) - build our own
- One loop; each request needs N more tokens; running first, then waiting; one budget; chunked prefill, prefix hits and speculative tokens are just different N.
- Effort: medium; the core is a few hundred lines of C++ plus tests.
- Performance: state of the art on one GPU; Sarathi-Serve-style stall-free batches by construction.
- Portability: pure CPU logic; works for any backend that can run a ragged batch.
- Learning value: very high; it is the current production design, and it is fully testable on a laptop.
- Risk: needs a backend that can execute mixed prefill+decode ragged batches with paged KV (attention kernel requirement), and hybrid models add special cases.

### Sub-options inside D
| Choice | Options | Trade-off |
|---|---|---|
| Preemption | recompute / swap / no-evict admission | Recompute: simple, default everywhere. Swap: more code, GPU-only benefit. No-evict: no preemption, lower throughput; best for CPU backend |
| Step order | decode-first (vLLM) / prefill-first (SGLang) | Decode-first protects ITL; prefill-first improves TTFT and throughput bursts |
| Policy | FCFS / priority / VTC fair | Each is a sort key + victim choice; priority needs aging |
| Overlap | sync / async one-step-ahead | Async: +GPU utilisation, + complexity (stale outputs, lagged stops) |
| Queue full | 429 / 503 | 503 + Retry-After matches "server overloaded" |

## Recommendation
**Option D: build a vLLM-V1-style unified token-budget scheduler in the engine core. Confidence: high.**

Why:
1. It is the current best-known design (vLLM V1, and Sarathi-Serve's evidence for chunked, stall-free batches).
2. Nothing reusable exists at this layer; every engine builds its own, so "build" is not a vanity choice here. This matches the brief: reuse kernels, tokenizers and comms, but the scheduler is the engine's own logic.
3. It is pure CPU code: designable, testable and benchmarkable (with a simulated model runner) on the owner's 6-core laptop, before any GPU is rented. SGLang's own simulator shows this is a serious technique, not a toy.
4. One model covers chunked prefill, prefix caching, preemption and later speculative decoding, so extensibility (goal 6) comes from the design, not from many special cases.

Concrete design rules:
- **Interface:** `add_request`, `abort_request(id)` (safe at any time), `schedule() -> StepPlan {id: num_tokens, block tables, preempted, finished}`, `update(step_result)`. The model runner never decides who runs.
- **KV manager boundary:** the scheduler only calls `can_allocate / allocate_slots(req, n) / free(req) / prefix_hit(req)`; it never touches block internals. Keep an `export/import blocks` hook for future offload and disaggregation.
- **Policy plug-in:** a small `Policy` interface (waiting-queue order + victim choice). Ship FCFS; priority with aging later; VTC fairness as an optional portfolio item.
- **Preemption:** recompute, all-or-nothing, victim = latest admitted (FCFS) or lowest priority. No swap in v1. Offer a "no-evict" admission mode, and make it the default on the CPU backend (F6 caveat).
- **Order:** decode-first with a token budget (vLLM rule) plus a long-prefill cap. Make prefill-first a config switch only if measurements justify it.
- **Backpressure:** bounded waiting queue by count **and** pending tokens; 503 + `Retry-After` when full; per-request max queue time and max total time; 429 kept for per-client rate limits.
- **Speculative-ready:** allow `num_tokens > 1` for decoding requests and a rollback call, from day one. Implement n-gram speculation after M4.
- **Synchronous loop first,** async/overlap scheduling later as a measured optimisation with before/after numbers.
- **Determinism for tests:** a `FakeRunner` that returns scripted tokens and a step-time model, so scheduler behaviour (fairness, starvation bounds, preemption, cancellation) is tested in CI without a GPU.

### Reuse / abstract / build
| Component | Approach | Choice | Why | Confidence |
|---|---|---|---|---|
| Batching model | Build | Continuous, iteration-level, unified token budget | Industry standard; no reusable library | High |
| Step scheduler core | Build | vLLM V1 design ported to C++ (credit vLLM, Apache-2.0) | Core learning goal; pure CPU logic | High |
| Scheduling policy | Abstract | `Policy` interface; FCFS now, priority+aging later, VTC optional | Extensibility without rewrites | High |
| Scheduler ↔ KV manager | Abstract | Narrow allocate/free/prefix interface | Lets KV manager (domain 5) and backends change independently | High |
| Chunked prefill | Build | Falls out of the token budget; long-prefill cap | Big latency win on one GPU | High |
| Preemption | Build | Recompute only; no-evict mode for CPU | Simplest; evidence says swap rarely wins | High |
| Swap to CPU | Skip (v1) | - | Removed by vLLM V1; extra memory pool | High |
| Queue / admission / backpressure | Build | Bounded by count and tokens; 503 + Retry-After; timeouts | Reliability goal; small code | Medium |
| Cancellation | Build | `abort(id)` applied at step boundary; frees blocks | Needed for disconnects | High |
| Async / overlap scheduling | Defer | After profiling on GPU | Gains mostly for small models; adds lag/complexity | Medium |
| Speculative decoding | Defer (design now) | n-gram first, EAGLE much later | Helps low-load latency; scheduler hook is cheap now | Medium |
| Disaggregated prefill/decode | Defer (Won't v1) | KV export hook only | Needs 2+ GPUs and RDMA; not a throughput win | High |
| Cache-aware routing across replicas | Defer | Reuse an external router later (e.g. SGLang's router, unverified fit) | Multi-replica only | Low |
| Scheduler simulator / fake runner | Build | Small C++ fake runner + trace replay | CPU-only testing; benchmark logic offline | High |

## Impact on the PRD
Requirements (mapped to the draft [functional requirements](../../prd/functional-requirements.md), section 8.2):

| Item | Change | Reason |
|---|---|---|
| FR-S1 continuous batching | Keep (Must) | F1 |
| FR-S2 mixed prefill+decode under a token budget | Keep; state "unified `{request: num_tokens}` plan, decode-first" | F2, F3 |
| FR-S3 chunked prefill | Keep; add long-prefill cap; consider moving earlier (it comes almost free with FR-S2) | F2 |
| FR-S4 preemption | Keep recompute as Must; **drop swap from Should to Won't (v1)**; add "no-evict admission mode, default on CPU backend" | F6 |
| FR-S5 limits | Add a pending-token cap; **change full-queue response to 503 + Retry-After** (keep 429 for rate limits); align with PRD api.md error table | F8 |
| FR-S7 FCFS, starvation-free | Keep; verify with a max-queue-wait test using the fake runner | F7 |
| FR-S8 priority | Keep as Could; add "with aging so low priority cannot starve" | F7 |
| FR-S9 cancellation | Keep; add "safe during chunked prefill" | F8 |
| FR-D7 speculative decoding | Keep as Later; add a Must design requirement: "scheduler supports >1 token per decode step and rollback" | F10 |
| New: FR-S10 | Scheduler `Policy` and KV-manager interfaces documented and unit-tested (ties to NFR-Q7) | Extensibility goal |
| New: FR-S11 | Fake model runner + trace replay for CPU-only scheduler tests in CI | Constraints; F4 simulator precedent |
| New: FR-S12 (Could) | Per-client fair scheduling (VTC) | F7; portfolio value |
| Scope table | Disaggregation stays Won't for v1; async scheduling becomes Later (measured) | F9, F11 |

Metrics to add or confirm (PRD observability): preemptions per request, scheduled tokens per step (budget use), prefill vs decode tokens per step, queue time, rejected-by-reason (queue full / timeout / too long).

Benchmarks to add (domain 14): a **mixed workload** (many short chats + periodic 4k-token prompts) to show chunked prefill's ITL effect; an **overload** test (arrival rate above capacity) to show bounded queue and clean rejections; a **memory-pressure** test to show preemption keeps outputs identical.

Risks:
- Chunked prefill depends on a prefill attention kernel over paged KV (FR-G2). If own kernels are late, the scheduler cannot be shown at its best on GPU. Mitigation: show it first on the CPU backend and with the fake runner.
- Hybrid (Mamba) and multimodal models add scheduler special cases (vLLM has Mamba alignment and encoder budgets). Keep them out of v1 scope.
- CPU-backend preemption by recompute is very slow; without the no-evict mode, CPU serving under load would thrash.
- vLLM's scheduler changes every release; porting "whatever main does" is a moving target. Port the V1 core idea and cite the version studied (v0.34.0).

Open questions for the owner:
1. Full queue: 503 (recommended) or 429 as in the draft PRD?
2. Is priority scheduling wanted in v1 (it is cheap), or kept as Could?
3. Is per-client fairness (VTC) interesting as a portfolio feature after v1?
4. Should chunked prefill move from v0.14 to v0.7, since it comes almost free with the token budget?
