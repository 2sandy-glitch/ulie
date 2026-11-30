# ULIE risk register

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Status: v1.4, 2026-11-30 (amendment below). v1.3 of 2026-11-26 is kept unchanged under it.

## Amendment 2026-11-30: build phase (D23-D35)

Phase 0 is closed ([D25](decisions.md)) and the December plan replaces the milestone plan
([D26](decisions.md), [plan/timeline.md](plan/timeline.md)). Read the register below with these changes:

- **Milestones M1-M5** are now the long-term roadmap ([plan/roadmap.md](plan/roadmap.md)). Where a
  row says "M1-M3", read the matching v0.1.0 checkpoint CP1-CP5 in the timeline.
- **Spike gates are replaced by plan checks.** S1-S3 no longer gate milestones. Their open pass
  checks become task done-checks in [plan/tasks.md](plan/tasks.md) (S3's scheduler is ported in
  the plan; S1/S2 checks run with the GPU tasks). See [spikes/README.md](spikes/README.md).
- **RK-06 doc drift** is handled by the doc freeze in D25: new rules are short decisions or RFCs,
  not PRD growth. The base added user and developer pages, so the line cap in RK-06 is retired.
- **RK-12 review backlog:** D23-D35 are accepted by owner direction on 2026-11-30. Earlier items
  keep the RK-12 handling.

New risks:

| ID | Risk | L | I | Score | Mitigation | Early warning | Contingency | Owner |
|---|---|---|---|---|---|---|---|---|
| RK-34 | **The 18-day timeline is too short.** The old backlog estimated about 64 weeks for full v1. v0.1.0 is a much smaller cut, but still depends on AI coding agents writing most code against locked golden tests ([D26](decisions.md), [D27](decisions.md)) | 5 | 4 | 20 | Scope fixed in [plan/scope.md](plan/scope.md). Tests before code. Daily status update. Checkpoints CP0-CP5 | A checkpoint misses its date by more than 1 day | Slip rule: cut stretch first, then move chunked prefill and prefix cache to v0.2. Never cut correctness tests. Release date may move; scope cut is recorded in the status cut log | Plan |
| RK-35 | **Competition from vllm.cpp.** A large, agent-written C++ vLLM port already exists under Apache-2.0 ([improvements §1-2](research/improvements.md)). ULIE cannot win on breadth | 5 | 3 | 15 | Position on readability, older and consumer GPUs, native Windows, one CUDA/HIP source and honest roofline-% numbers ([D24](decisions.md)) | A peer engine adds the same niche (Turing, Windows, readable core) | Keep ULIE as a learning and portfolio engine with honest comparisons; do not chase feature parity | Plan |
| RK-36 | **Build targets are untested on real hardware.** Most NVIDIA, AMD, CPU and OS targets only compile in CI until the testing week (2026-12-20 to 2026-12-24). Hardware-specific bugs (warp 32 vs 64, RDNA vs CDNA, missing BF16) may appear late ([D23](decisions.md), [D31](decisions.md)) | 4 | 4 | 16 | Run-time capability detection, fallback chain with a log line, kernel-vs-CPU-twin tests, compile checks for every target with register and spill reports, portable test kit ([ADR-0024](adr/0024-portable-test-kit-and-compatibility-matrix.md)) | `ulie selftest` fails on the first owner machine | Mark the cell "built only" or "fails" in the [compatibility matrix](testing/compatibility-matrix.md); ship v0.1.0 with honest status; fix in v0.1.x | Test |
| RK-37 | **The planned interfaces have not met real code.** Spike gates are gone, so design errors in the engine loop, graph-safe forward or KV layout (D28-D30) show up only during the build | 3 | 4 | 12 | Each module page lists its tests; interface changes go through an RFC ([D35](decisions.md)) | A task needs an interface change not in its module page | Write a short RFC, decide the same day, record the ADR outcome | Build |

## What this is

This page lists the things most likely to stop ULIE, or to make it wrong, slow or late.
Each risk has a score, a plan to reduce it, a sign that it is starting to happen, and a
fallback if the plan fails.

It is built from four risk reviews of the phase 0 research: technical correctness;
hardware, cost and dependencies; performance, reliability and security; and schedule,
scope and people. Overlapping risks were merged. The source IDs are listed at the end.

How to use it:

- Read the top of the table first. It is sorted by score.
- At every milestone close, re-score each row and check its early warning
  ([milestones §17.9](prd/milestones.md#179-checks-at-every-milestone-close)).
- When a risk happens, follow its contingency and record any scope change as a new ADR.
  Decisions D1-D21 are not reopened here ([decisions](decisions.md)).

Things to know:

- **Owner.** ULIE has one developer. The Owner column names the *role* the developer is
  in when they act on the risk: Build (engine code), Test (correctness and CI), Ops
  (hardware, budget, environments), Security, or Plan (scope, schedule, review).
- **Scores are judgement.** Every L and I value is our estimate from the research notes,
  not a measurement. Thresholds such as "1.5x the estimate" or "20% idle GPU" are targets
  to confirm after the first T4 runs.
  Scores are current: they assume the mitigations already in the milestone plan, not ones
  still to be built.
- **Milestones** follow [prd/milestones.md](prd/milestones.md): 0b (Phase 0b gate),
  M1 (CPU foundations), M2 (T4 + API), M3 (serving core), M4 (models and optimisation),
  M5 (v1.0). The Milestone column shows where the risk first bites.
- **Spikes** are short, time-boxed experiments. Each runs before the work it protects.
  The spike set S0-S3 is defined in one place only:
  [plan/milestones.md §4](design-history/milestones.md#4-spike-gates). This page links to it and does
  not restate it. The project-killer checks K1, K2 and the doc freeze DF are defined
  [below](#top-3-project-killing-risks-and-their-checks), together with the one
  [minimum portfolio](#minimum-portfolio) that RK-02, RK-11 and K1 all use.

## Scoring

| Score | Likelihood (L) | Impact (I) |
|---|---|---|
| 1 | Very unlikely | Small annoyance, no plan change |
| 2 | Unlikely | Costs days; one feature degraded |
| 3 | Possible | Costs weeks, or a published claim is weakened |
| 4 | Likely | A milestone slips, or a Must is missed or wrong |
| 5 | Almost certain, or already happening | The project stops, or ships wrong output |

Score = L x I (1-25).

| Score | Band | What we do |
|---|---|---|
| 15-25 | High | Act before or during the next milestone. Check weekly. |
| 9-14 | Medium | Mitigation is in the milestone plan. Check at milestone close. |
| 1-8 | Low | Watch list only. |

## Register

Sorted by score, then by impact.

| ID | Risk | Category | L | I | Score | Mitigation | Early warning | Contingency | Owner | Milestone | Spike |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RK-01 | **Scheduler and KV bookkeeping bugs** give silently wrong output or leak blocks. Causes: wrong ref count, double free, off-by-one in a block table or `last_page_len`, stale `num_computed_tokens` after recompute preemption, a prefix-cache hit on a half-written block, a cancel that frees blocks a step still uses, or a copy-on-write fork with a wrong ref count: `n` > 1 forks (FR-D15, FR-S19, Must at M3 since the 2026-11-26 PRD amendment) that share a partly filled last prompt block all write into it, which corrupts the other choices silently. Forks make shared ref counts the normal case, not an edge case. Output stays fluent; free KV slowly falls until every request gets 503 ([recommended-stack](research/recommended-stack.md#what-we-build-ourselves-and-why), [feasibility §6](research/feasibility.md#6-biggest-risks-and-how-each-is-reduced), [reliability](research/domains/reliability.md), [memory-and-kv-cache](research/domains/memory-and-kv-cache.md)) | Technical | 4 | 5 | 20 | One engine thread owns all scheduler and KV state; cancels arrive only as messages. Invariant check after every step in debug builds (free + used = total, ref counts >= 0). Fuzzed trace replay with a fake runner in CPU CI. Identical output with prefix cache on and off, and under memory pressure. Hash only full blocks; verify every hit token by token. 1-hour soak: process RSS and used KV blocks at idle grow < 1% (NFR-R37). Block manager runs under ASan/UBSan with fuzzed trace replay at the start of M3; the Python S3 engine is the reference oracle and trace generator (FR-S13). Forks share only full blocks, or copy the partial last block on first write (FR-K19); invariant: each block's ref count equals the number of block-table references to it. The M3 ASan trace-replay suite includes fork, copy-on-write and free (S3 did not test them: ref counts were always 1). Test: `n` = 4 equals 4 separate seeded runs (FR-D15) | Invariant check fires. Free blocks after idle < total. Cache-on and cache-off outputs differ. Batch-1 vs batch-32 outputs differ beyond the RK-17 tolerance | Prefix cache off by default until fixed. FCFS with no-evict admission (no preemption). Publish concurrency only up to the highest level where the 1-hour soak and the cache-on/cache-off equality both pass; state that level in the M3 report | Build | M3 (M4 for sliding-window KV) | S3 (oracle only) |
| RK-11 | **The portfolio stalls before it is showable.** Long invisible work (scheduler, KV, fuzzing) drains motivation; milestones have no dates. The best showcase (batched serving, benchmark report) arrives only at M3, roughly 18-29 person-weeks in; an interview loop or a new job may come first ([milestones §17.11](prd/milestones.md#1711-effort-and-gpu-budget-per-milestone)). The owner is actively job-hunting now, so an interview before M3 is likely, not just possible | People | 4 | 5 | 20 | Small visible wins in each milestone (first greedy token matching HF, first T4 kernel passing). One short public post per milestone. Each milestone is a standalone portfolio piece with README, demo commands and numbers. Interview talking points early: paged decode kernel, HF-exact correctness, roofline %. Each milestone gets a target calendar window at its start, set from the logged pace (RK-02); missing it by 50% triggers the minimum-portfolio path. K1 passes only if the projected minimum-portfolio date is no later than the owner's written deadline | No commit for 2 weeks. Work drifts to docs or tooling. An interview is booked before M3 closes | Cut to the [minimum portfolio](#minimum-portfolio). Write a "state of the project" page and freeze at the last closed milestone | Plan | M2, M3 | K1 |
| RK-02 | **Total effort is too large for one developer.** Phases 1-4 are about 30-50 person-weeks of focused work (estimate), 9-18+ months part time ([feasibility §7](research/feasibility.md#7-effort-estimate-per-phase)) | Schedule | 5 | 4 | 20 | Strict Must/Should split. Each milestone ends in a demo. At M1 start the owner states hours per week, and the milestone estimate becomes a target number of calendar weeks. Log hours weekly against it. Check K1 gives the first measured pace (owner-logged hours only, RK-31) | M1 takes more than 1.5x its estimate in hours or calendar weeks. Logged hours below 70% of the stated weekly hours 3 weeks in a row | Apply the slip list ([§17.10](prd/milestones.md#1710-what-may-slip-and-what-may-not)): GGUF, MoE, worker mode, own prefill kernel, FP8, graphs move to v1.x; the SGLang comparison may slip to M5 (§17.10). Fall back to the [minimum portfolio](#minimum-portfolio); declare v1.0 at its end plus the MI300X test run | Plan | M3-M5 | K1 |
| RK-06 | **Doc-first drift.** 28,072 lines of Markdown under `docs/` on 2026-11-26 (about 16,000 on 2026-11-24), 22 ADRs and no engine code yet (`src/` does not exist). Later the same day it was 29,431 lines (+4.8%), after a PRD and ADR-0016/0017 amendment for vLLM/SGLang parity (FR-D15 to Must, FR-S19, FR-S20); more planning is queued before M1. Docs must also be kept in sync with code later. This is already happening | Schedule | 5 | 4 | 20 | Time-box Phase 0b to 1-2 weeks ([feasibility §7](research/feasibility.md#7-effort-estimate-per-phase)). Freeze the PRD after sign-off; change only through ADRs. No new research note without a decision it unblocks. Spikes produce code, not docs | Phase 0b started 2026-11-25 (first spike code); gate date 2026-12-09. Warning: no commit under `src/` by 2026-12-09, or `docs/**/*.md` grows more than 5% over the 28,072-line baseline (2026-11-26) before that commit (cap 29,476 lines). Current: 29,431 (2026-11-26, +4.8%, about 45 lines left). Edits to existing files that only delete text or replace it with a link do not count; new files do. A new doc is started while a spike is open | Doc freeze DF (top 3) now, not as a contingency. Plan only M1 tickets in detail. Later milestones keep one-line goals until M1 closes | Plan | 0b, M1 | DF, K1 |
| RK-03 | **Layout bugs give fluent garbage.** RoPE "rotate half" vs interleaved, partial rotary, QK-norm placement, tied embeddings, wrong weight-name map, wrong GQA head mapping, later MoE router details. Also FP16 overflow and GGUF layout (RK-14, RK-15) end in the same silent failure ([model-architectures](research/domains/model-architectures.md), [feasibility §6 risk 4](research/feasibility.md#6-biggest-risks-and-how-each-is-reduced)) | Technical | 4 | 4 | 16 | Each registry entry records its RoPE layout. Tiny random-weight HF checkpoints per family in CI. Per-layer activation dump compared with HF forward hooks, to find the first diverging layer. CPU FP32 reference checked first with a tight tolerance. Long-context fixtures: one HF fixture per model at >= 8k tokens (or the T4 KV maximum), and prompts that end exactly on, one before and one after a block and a prefill-chunk boundary (RoPE precision at large positions, int32 offsets, sliding-window edges fail only at length) | Greedy match < 99% on the first prompts. Perplexity far above HF's. Divergence at layer 0 or the first attention output | Bisect layer by layer with the dump tool. Hold back the new family; earlier families stay shippable | Test | M1 (Qwen3-0.6B), M4 per new family | - (see note) |
| RK-04 | **One bad kernel or request takes down every stream.** A CUDA illegal address or device assert is sticky: the process must restart. In single-process mode (D17) all in-flight streams fail and the service is down for weight load, KV allocation and warm-up. An out-of-vocab token id can trigger this from the API ([reliability](research/domains/reliability.md), [security-and-supply-chain](research/domains/security-and-supply-chain.md)) | Reliability | 4 | 4 | 16 | Errors classed per backend; unknown codes treated as sticky (NFR-R04). Check at each step's sync point (NFR-R05). Readiness 503 and non-zero exit (NFR-R06). Validate every token id against `vocab_size`; no asserts on input-derived values (NFR-S21). compute-sanitizer memcheck on every GPU kernel test (NFR-R36). Restart path proven on the T4 (NFR-R40) | Sanitizer finds anything. OOB fault-injection run does not exit cleanly. Exit after a sticky error takes > 10 s (NFR-R06), or exit to `/ready` 200 takes > 60 s for Qwen2.5-1.5B on the T4 (target, confirm at M3). An API fuzz case gives 5xx or an exit | Trigger: NFR-R40 restart-to-ready > 60 s, or more than 1 request-triggered sticky crash per milestone. Then pull worker mode (NFR-R25) into the next milestone so only the worker restarts (a fallback, not a change to D17), and move an equal-size Should out (for example the Kubernetes example), by ADR. Treat request-triggered crashes as security bugs with an advisory | Build | M2 (detect), M3 (restart proof) | - |
| RK-05 | **The learning curve is steeper than planned.** The owner learns modern C++, CUDA and HIP while building; estimates assume focused work, not learning time. The owner's C++ and CUDA experience is not yet recorded ([feasibility §7](research/feasibility.md#7-effort-estimate-per-phase)). With no local GPU, every CUDA lesson also pays the remote loop cost (RK-27) | People | 4 | 4 | 16 | Owner records C++ and CUDA experience before M1. Check K1 measures review-and-explain pace; the first M2 kernel is timed in owner-logged hours against a pre-written estimate. Easy to hard: CPU, then T4, then paged and batched. Learn, test, build, measure, write up for each step. CPU twin is the reference for every kernel | The first owner-written kernel (or the first M2 kernel) takes more than 1.5x its pre-written estimate in owner-logged hours | Use library paths (cuBLAS; FlashInfer if S1 passes). Keep only paged decode attention as the own-kernel showcase; other own kernels become Could | Plan | M1-M3 | K1 |
| RK-07 | **Scope creep from the six goals.** Hardware-, model- and environment-agnostic, performance, reliability and extensibility each invite one more backend, model or feature ([brief](research/brief.md), [feasibility §1-§3](research/feasibility.md)) | Scope | 4 | 4 | 16 | Follow D8-D21 exactly. Every new item needs a requirement ID, priority and milestone, or it goes to phase 5. Later and Won't rows are binding. RadixAttention, overlap scheduling and beam search are Should at M4 (E4.10, FR-K20/S21/S20) since 2026-11-26 (D22) | A ticket or PR with no requirement ID. A milestone's ticket count grows after it starts. An item from the vLLM/SGLang parity review is added to M3/M4 without an equal-size Should moved to v1.x (already happened once: the 2026-11-26 amendment made FR-D15/FR-S19 Must at M3 and added FR-S20 at M4; recorded as D22, the equal-size swap is still owed) | Move the item to phase 5 with a one-line reason. A truly needed Must swaps out a Should of the same size | Plan | M2-M5 | - |
| RK-08 | **Benchmark results are not credible.** ULIE is likely slower than vLLM and llama.cpp. Disputes come from default vs tuned flags and unequal KV budgets. Kaggle is shared and noisy. A Python load client at 100 concurrency on a small box can be the bottleneck. The laptop has 16 logical CPUs (`nproc`, 2026-11-26; `lscpu`: 8C/16T); the brief's "6-core" is wrong (update PRD 18.3 #21) ([feasibility §6 risk 7](research/feasibility.md#6-biggest-risks-and-how-each-is-reduced), [testing-and-benchmarking](research/domains/testing-and-benchmarking.md)) | Performance | 4 | 4 | 16 | Follow the [benchmark protocol](design-history/benchmarking.md): pinned versions, warm-up excluded, defaults and tuned with the same search budget, same KV budget, raw files committed, spread reported. Fake-model client check (NFR-P06). Client on separate cores or machine. Headline numbers from rented, dedicated GPUs. Tell the story through roofline % and memory efficiency. Record each competitor's attention backend and the driver from its startup log; vLLM on the T4 likely falls back to `TRITON_ATTN` ([vllm](research/engines/vllm.md), unverified). Never claim a T4 win against a fallback backend. If the Kaggle driver is below 580, run the 0b baselines on a rented 3090 or 4090 (RK-13) | Run-to-run spread > 5% (coefficient of variation over 3 runs). Fake-model run > 5% off its set rate. Client CPU at 100%. A result cannot be rebuilt from its JSON | Publish only rented-GPU numbers as headlines; label Kaggle numbers indicative. Publish misses with reasons (NFR-P01). Publish only concurrency levels that pass the client check | Test | 0b baselines, M2, M3, M5 | - |
| RK-10 | **Code is merged without full understanding.** If code moves faster than learning, the portfolio cannot be defended in interviews and bugs in unfamiliar C++/CUDA go unnoticed. Already starting: spike code is being produced by an agent faster than it is reviewed (RK-31) | People | 4 | 4 | 16 | Small diffs, each preceded by a short concept explanation and quiz (3 questions written by the agent per core PR, answered by the owner in the PR thread). The owner reviews the core pieces (paged KV, scheduler, decode kernel) line by line before approving. Each write-up explains *why* in the owner's words. "Can I explain it?" is a review check | Any PR touching the block manager, scheduler or decode kernel merges without an owner comment and a quiz answer; or under 80% of all merged PRs in a milestone carry one. In the milestone write-up the owner cannot answer, without notes, 3 set questions (block size, ref-count rule, preemption choice) | Stop features for one cycle; walk through and rewrite the unclear module | Plan | M1-M5 | K1 |
| RK-22 | **Own paged decode attention and memory-bound kernels are too slow.** They miss >= 70% of the bandwidth roofline at batch 1 (NFR-P07, Must by M5). The >= 50% at batch 64 is a Should (NFR-P08; only reporting it is Must). I4 rests on NFR-P07 (REF-T and REF-L, Must by M5). At batch 1 the step is mostly weight GEMV (cuBLAS) plus launch and host overhead, not our attention kernel: about 300 small launches per token against a ~12 ms weight read for Qwen2.5-1.5B on the T4 (rough estimate). CUDA graphs and fusions (NFR-P19) may slip (§17.10) while NFR-P07 may not; that conflict raises L FlashInfer and FlashAttention carry years of tuning ([quantization-and-optimization](research/domains/quantization-and-optimization.md), [recommended-stack](research/recommended-stack.md)) | Performance | 4 | 4 | 16 | Ops registry (D10) lets own and library kernels sit side by side. Roofline probes per device (NFR-P04). Simple split-K decode first, then profile before tuning. Fuse small ops (RMSNorm + residual, RoPE + KV write). Measure the non-GEMV share of step time at the first T4 run; if over 20%, decode-only CUDA graphs at batch 1 stop being slippable for NFR-P07. See RK-21 | First T4 run < 50% of measured copy bandwidth at batch 1. Low occupancy or uncoalesced loads in Nsight | Use FlashInfer decode on NVIDIA if S1 passed. If NFR-P07 is missed at M5 close, record an ADR that either downgrades NFR-P07 to Should with the measured %, or meets it on REF-L only. Never publish it as met | Build | M2 (batch 1), M3 (batch 64) | S1, S2 |
| RK-27 | **The GPU edit-build-test loop is slow because there is no local GPU.** Every kernel change goes to Kaggle, Modal or a rental (D6). On Kaggle that means `kaggle kernels push`, waiting for a session, then building CUDA, the FetchContent deps and the Rust tokenizer shim from scratch on a small CPU with no saved build cache. It needs internet in the session and uses the about 30 GPU-h/week quota; Kaggle is "not reliable as gating CI" ([testing-and-benchmarking](research/domains/testing-and-benchmarking.md)). Nsight counters are likely blocked there (RK-20), and whether compute-sanitizer runs there is unverified, yet NFR-R36 needs memcheck on every GPU kernel test. A 20-40 minute loop multiplies RK-05 and RK-02 | Schedule | 4 | 4 | 16 | Check K2 times the loop first. Build with `-arch=sm_75` only during development. Build binaries in a container whose glibc is no newer than Kaggle's image. Time the `kaggle datasets version` upload/processing step inside the loop measure. Compile on the laptop (nvcc needs no GPU) and upload the binary as a Kaggle dataset. Scripted `kaggle kernels push` runs. Keep the template instantiation list minimal (head dims x dtypes). The CPU twin passes before any GPU run. Cap nvcc parallelism on the 14 GB laptop (`-j4` or a CMake job pool) | Median loop over 10 min across 5 runs (K2's pass line). More than 30% of Kaggle hours spent building. compute-sanitizer missing on Kaggle. OOM-killer entries in `dmesg` during builds | Rent an RTX 3090 with SSH at about $0.22/h for kernel-heavy weeks, budgeted as a line in the milestone spend log. Run sanitizer jobs on Modal or the rental. If compute-sanitizer is unavailable on Kaggle, change NFR-R36's verification to "Kaggle T4 or rented sm_75+ GPU" through an ADR | Build | 0b, M2 | K2 |
| RK-12 | **Owner review backlog blocks progress.** D8-D21, all ADRs, the NFRs and the PRD are "pending owner review", and the Phase 0b gate needs sign-off ([decisions](decisions.md)). Already happening | Schedule | 5 | 3 | 15 | Review in order of what blocks M1 first: D9 language, D11 tokenizer, D15 formats, D21 FetchContent. Each doc gets a one-page sign-off table (Accept / Change per row), not a full re-read. Sign-off tables written by 2026-11-28. Unticked rows are accepted by default on 2026-12-05 and recorded in decisions.md; a later change needs an ADR | A sign-off table is empty after 1 week. Open questions unanswered when M1 tickets start | Start M1 on the documented defaults; record later changes as new ADRs. After 2026-12-05 (defaults recorded), re-score to L2 I2 = 4 and move to the watch list | Plan | 0b, M1 | - |
| RK-31 | **Work depends on an AI coding agent.** Docs and spike code are largely produced by an agent under a weekly usage cap. (a) Measured pace is the agent's, not the owner's, which breaks the RK-02 and RK-05 data. (b) A cap, price change or outage stops work. (c) It speeds up RK-06 (docs) and RK-10 (code not understood) | People | 5 | 3 | 15 | Log owner hours and agent sessions apart. Pace estimates use owner-written or owner-explained code only. Agent budget per week set at milestone start; the M1 agent budget is set before K1's M1 forecast. Agent sessions logged per task in K1 and after. Core modules (paged KV, scheduler, decode kernel) typed or explained line by line by the owner | Agent usage over 80% of the weekly cap before Thursday. A milestone task done with zero owner-logged hours. Docs grow faster than code (RK-06) | Pause agent-generated docs. Agent limited to tests and reviews while the owner writes the core code | Plan | 0b-M5 | K1 |
| RK-33 | **Planning docs contradict each other.** Already happening: risks.md v1.1, plan/milestones.md and the built spike code gave three different S1-S3 sets; PRD 18.1 #9 and DP-05 still name tokenizers-cpp, which RK-19 rejects; MVP §6 "Spike S3 shows...". It now blocks the 2026-12-09 gate decision: PRD 17.2 rows 2-3 make S1 **and** the vLLM/llama.cpp baselines M1 blockers, plan §4 says S1 gates "M1 start", and v1.2 of this page called S1 optional | Plan | 5 | 3 | 15 | One owner per fact: spike definitions live only in plan/milestones.md §4, and other docs link to it. At commit, grep for `S[0-4]` and `tokenizers-cpp` across docs/ | Two docs define the same ID differently. PRD 17.2 and plan §4 disagree with this page on what blocks M1 | Fix in the owning doc. Others link, never restate | Plan | 0b | - |
| RK-14 | **FP16 overflow on the T4 for models trained in BF16.** The T4 has no BF16, so Qwen2.5/Qwen3 run in FP16; activations can hit inf or NaN ([quantization-and-optimization](research/domains/quantization-and-optimization.md), [inference-fundamentals](research/domains/inference-fundamentals.md)) | Technical | 3 | 4 | 12 | FP32 accumulation in RMSNorm, softmax, residual adds and GEMM. NaN/inf check on logits in debug builds plus a metric; a NaN fails only that request (NFR-R07). FP16-safe model list for the T4. BF16 path checked on a rented L4 or 3090 | NaN or inf logits. Greedy match drops only on the T4. Activation max-abs near 65,504 in the dump tool | FP32 residual stream on the T4 (slower, logged). Move the model off the T4 list to the L4 | Test | M2 | S2 (records T4 FP16 numerics) |
| RK-15 | **GGUF K-quant or tensor layout does not match ggml.** Q4_K/Q5_K/Q6_K bit packing and scales, or Q/K permutation and renames by llama.cpp's converter ([model-formats-and-loading](research/domains/model-formats-and-loading.md), [llama-cpp](research/engines/llama-cpp.md)) | Technical | 3 | 4 | 12 | Dequant each block type bit by bit against ggml on random blocks. Logits vs llama.cpp on a real Q4_K_M file. Report KL and same-top-token vs FP16. Fixed type list; reject others | Dequant mismatch. KL far above llama.cpp's published figure for the type | Ship GGUF F16 and Q8_0 only; K-quants move to v1.x (GGUF is a Should) | Build | M4 | - |
| RK-16 | **Own kernels fail at edge shapes, or HIP portability rots.** A kernel passes the grid but fails at non-block-multiple lengths, head_dim 64 vs 128, odd GQA groups, int32 offset overflow or races at high occupancy. Without AMD runs, CUDA-only habits (inline PTX, warp size 32) creep in; MI300X is wave64. Compile-only CI may not work on GPU-less runners (the `rocm/dev-ubuntu-24.04:10.2.0-full` image is 9.0 GB compressed, larger unpacked; Docker Hub 2026-11-27, vs 14 GB runner SSD) and hides runtime bugs. HIP sticky-error behaviour is undocumented ([hardware-and-accelerators](research/domains/hardware-and-accelerators.md), [feasibility §6 risk 5](research/feasibility.md#6-biggest-risks-and-how-each-is-reduced), [reliability](research/domains/reliability.md)) | Technical | 3 | 4 | 12 | One vendor header (D12). No inline PTX in shared kernels. Warp size from the capability struct. 64-bit KV offsets. Shape grids include edge shapes from real configs. compute-sanitizer memcheck on every GPU kernel test run (NFR-R36); racecheck at each GPU milestone close. ROCm compile job on every push from M2 with `--offload-arch=gfx942`, image cached. All HIP errors treated as sticky | ROCm job red > 1 week. `#ifdef __CUDA_ARCH__` fast paths outside optional kernels. Failures only at batch > 1 or long context. "No space left on device" in the ROCm job | Route a failing shape to the CPU or library path through the ops registry, logged. If the GitHub runner lacks disk for the ROCm image (9.0 GB compressed): run the compile job nightly on the laptop (Docker works, 248 GB free), or on a self-hosted runner while the repo is private (see RK-28). A short MI300X session at M3 (about 2 h, $5). Ship AMD as Tier 2 with gaps documented (D13) | Build | M2 (compile), M3, M5 (run) | S2 |
| RK-19 | **Tokenizer shim breaks the build or gives wrong ids.** HF tokenizers has no C API, so we write a Rust `extern "C"` shim. It complicates Windows MSVC and cross builds (CRT mismatch). v1.0 is at rc.5 and changes the API and about a dozen encode/decode results. Special tokens, `decode_stream` or the pre-tokenizer can be wrapped wrongly; a wrong id is silent ([model-formats-and-loading](research/domains/model-formats-and-loading.md), [feasibility §6 risk 9](research/feasibility.md#6-biggest-risks-and-how-each-is-reduced), D11) | Dependency | 3 | 4 | 12 | Pin the Rust crate `tokenizers = "=0.23.2"` (crates.io latest stable, 2026-09-03; 0.23.3 was Python-only), `rust-toolchain.toml` and `Cargo.lock`. Minimal shim: encode, decode, decode_stream, special tokens. Static lib with `/MD` matched to CMake. Ids identical to HF on a fixed corpus (English, Hindi, Tamil, code, emoji, special tokens, whitespace) plus round-trip. Windows, macOS and arm64 CI from the first tokenizer commit. Upgrade only as a deliberate change | Windows or arm64 CI fails in the Rust step (LNK2038). Any id differs on the corpus. Upstream ships 1.0 final | **Build break (MSVC or cross):** build the shim as a separate shared library with a pure C ABI, so no CRT objects cross the boundary. If that still fails on one platform, ship that Tier 2 platform with llama.cpp `llama_vocab` (GGUF only) and document the gap. **Id or API break:** stay on the pinned 0.23.2 until the corpus test passes on the new version. Do not switch to `tokenizers-cpp`: it wraps the same Rust crate through a C shim ([model-formats-and-loading](research/domains/model-formats-and-loading.md)) | Build | M1 (re-check M4) | First M1 ticket (was K3) |
| RK-20 | **GPU access and budget fail.** Free T4 quota (about 30 h/week) can be cut (the planned end of the T4 is RK-26). MI300X has two confirmed on-demand prices: RunPod Secure at $2.39/h, and AMD Developer Cloud (DigitalOcean) at $2.59/h, shown on the official pricing page on 2026-11-27 (page last updated 2025-06-03). Hot Aisle at about $2.99/h is unverified (a tracker page from Aug 2026). AMD may also grant 25 free credit hours. Idle pods and repeated runs can double the $100-170 plan. Nsight Compute counters are likely blocked on Kaggle ([hardware-and-accelerators](research/domains/hardware-and-accelerators.md), [feasibility §5](research/feasibility.md#5-hardware-and-cost-plan), [observability](research/domains/observability.md)) | Cost | 3 | 4 | 12 | CPU first; scheduler tests use a fake runner. L4 kept as the T4 successor. Modal and Colab as T4 backups. Apply early for AMD Developer Cloud credits. One scripted AMD session per milestone. Scripts ready before renting; auto-stop pods; commit results; spend log per milestone. Nsight Systems on Kaggle, counters on rented VMs. Read the Kaggle terms and GPU/internet rules once during K2 and keep the scripted loop within them (WL-28) | Quota page shows fewer hours. Spend > 50% of a milestone budget before half its GPU tasks are done. MI300X delisted or > $3/h | Drop rental-only Shoulds (FP8 KV, SGLang baseline, H100). If no MI300X is affordable, ship AMD as "compiles, not validated" (a recorded deviation from NFR-SC30; record as an ADR, per How to use it). Proposed hard cap, owner to confirm: total GPU spend $250 to v1.0; at $200, stop all rentals except the M5 MI300X run; spend log reviewed weekly | Ops | M2-M5 | - |
| RK-26 | **The free T4 reference ends mid-plan.** GCP stops supporting the T4 on 2027-08-01 ([deployment-and-environments](research/domains/deployment-and-environments.md)). Phases 1-4 run 9-18+ months from Nov 2026, so this date falls inside M4-M5. Kaggle runs on Google infrastructure, so it may follow the GCP date (inference, unverified). REF-T targets such as NFR-P10 are defined on the T4 | Hardware | 3 | 4 | 12 | Define REF-T as "cheapest available Tier 1 GPU with >= 16 GB (T4 today)". A swap is recorded by ADR and re-baselines NFR-P07/P10 on the new card (the L4 is already REF-L, so do not simply merge the two). Keep sm_75 paths isolated in the ops registry (WL-09) | Kaggle notice, or T4 missing from the accelerator list. GCP deprecation reminder | The L4 becomes the Tier 1 reference, about $15-25 per milestone ([feasibility §5](research/feasibility.md#5-hardware-and-cost-plan)) | Ops | M3 (re-baseline), M4-M5 | - |
| RK-30 | **Chat template renders differently from HF `apply_chat_template`.** A wrong template gives silently wrong output on the Must chat endpoint: the model sees a prompt it was not trained on ([recommended-stack §2](research/recommended-stack.md#2-serving-layer)). Was WL-04 | Technical | 3 | 4 | 12 | Byte-exact match on message fixtures per model. Other Jinja engine as a fallback. Template from the model only (NFR-S07, S08) | A fixture differs by any byte. Greedy match fine on raw prompts but poor on chat requests | Use the built-in template for the family (RK-23 contingency). Refuse models whose template fails the byte-exact fixture | Test | M1, M2 | - |
| RK-13 | **Kaggle/Colab T4 driver is below 580, so CUDA 13 builds do not run.** One dated Kaggle output shows driver 535; current value unverified. The T4 is a data-centre card, so `cuda-compat` (normally loaded through `LD_LIBRARY_PATH`) may bridge the gap; unverified on Kaggle. vLLM's default wheels and SGLang also need CUDA 13, so the D20 Must baselines may not run on the free T4 either ([deployment-and-environments](research/domains/deployment-and-environments.md), [feasibility §6 risk 2](research/feasibility.md#6-biggest-risks-and-how-each-is-reduced)) | Hardware | 4 | 3 | 12 | Run `nvidia-smi` in the first Kaggle and Colab session and commit the output. Try `cuda-compat` once; do not depend on it. Also build a CUDA 12.9 package (driver >= 525), as llama.cpp does (NFR-SC34). `ulie info` refuses to start with a found / needed / fix message. This is a 5-minute check (`spikes/s1-flashinfer-t4/env_report.sh`, not yet run on 2026-11-26), not a standing risk. Once it runs: driver >= 580 gives L1 I3 = 3 (watch list); driver < 580 closes it as an issue, CUDA 12.9 becomes the primary T4 package (NFR-SC34), residual risk L2 I2 = 4 for CUDA-13-only features | First-session driver < 580. `cudaErrorInsufficientDriver`. Kaggle assigns a P100 (Pascal, which CUDA 13 cannot target) instead of a T4; a secondary source says Kaggle retired the P100 on 2026-09-15 (unverified) | CUDA 12.x becomes the primary T4 package; CUDA 13 only on rented cards. If neither works, move GPU work to a rented RTX 3090 (about $0.22/h community, $7-11 for 30-50 h). Baselines on a < 580 driver: vLLM 0.32.0 (`CUDA_VARIANT=cu129`, last CUDA 12.9 release) and SGLang 0.5.19 (`lmsysorg/sglang:v0.5.19-cu129`, last CUDA 12 tag); on T4 SGLang may need `--attention-backend triton --sampling-backend pytorch` | Ops | 0b, M2 | K2 (S0) |
| RK-17 | **HF match tests are flaky or use the wrong tolerance.** GPU reductions are non-deterministic, outputs change with batch size, FP16 differs from HF's FP32/BF16, and logit-processor order may differ. Tests fail at random, or a loose tolerance hides bugs ([testing-and-benchmarking](research/domains/testing-and-benchmarking.md), [inference-fundamentals](research/domains/inference-fundamentals.md)) | Technical | 4 | 3 | 12 | Two tiers: tight logits tolerance on CPU FP32; on GPU, top-k logprob closeness (vLLM method) plus >= 99% greedy match at batch 1. Fixed batch order in tests. HF fixtures stored with the pinned `transformers` version. Long-context and boundary fixtures as in RK-03. Quarantine: a test that fails then passes on rerun at the same commit is quarantined within 1 day with an issue link; quarantined tests still run and report; at most 5; one older than 2 weeks blocks the milestone close. A PR may not loosen a tolerance without an ADR-linked reason | Same commit passes and fails on reruns. A PR loosens a tolerance. Mismatches cluster at near-tie tokens | Compare top-k sets only past the first divergence. Deterministic cuBLAS settings in GPU tests. Report the mismatch rate | Test | M1 (CPU), M2 (T4) | S3 (CPU tier) |
| RK-18 | **Model-config spec churn.** `rope_scaling` with `type`, then `rope_type`, then `rope_parameters`; `layer_types`; `text_config` nesting. A new model or `transformers` release is refused, or worse, misread ([model-architectures](research/domains/model-architectures.md), [recommended-stack §5](research/recommended-stack.md#5-model-registry-formats-and-tokenizer)) | Technical | 4 | 3 | 12 | Normaliser outputs one internal `ModelConfig`. Unknown keys that change the maths are refused, never ignored. Golden configs pinned by Hub revision in CI. A tiny-random test per config variant | A supported model's new revision fails to load. A `transformers` release note mentions config changes | Pin model revisions in the compatibility matrix; refuse newer ones until tested | Test | M1, M4 | - |
| RK-21 | **Host overhead per step dominates small models.** Scheduler work, per-step syncs, sampling copy-back, detokenisation and SSE writes leave the T4 idle between short steps (Qwen3-0.6B) ([vllm](research/engines/vllm.md): V1's "up to 1.7x" came mostly from lower CPU overhead; [scheduling-and-batching](research/domains/scheduling-and-batching.md)) | Performance | 4 | 3 | 12 | One sync per step (NFR-R05). Persistent batch and reused input buffers. Detokenise on the HTTP side of `EngineChannel`. Measure host time per step from the first GPU run. CUDA graphs in M4 (NFR-P19) | Nsight Systems shows GPU idle > about 20% of step time at batch 1. Host time grows with batch size | Pull decode CUDA graphs into M3 (see RK-22). Overlap scheduling of step n+1 with GPU step n (FR-S21, M4): on by default only if measured faster (ADR-0017 amendment); `--no-overlap` kept. Decisions are one token stale (stop, abort and preemption see the last token late). It must pass the RK-01 trace-replay, cache-on/off and abort-fuzz suites unchanged; a token produced after a stop is discarded and covered by a test. Publish the miss (NFR-P01) | Build | M2, M3 (NFR-P28) | - |
| RK-23 | **HTTP layer limits and abuse.** cpp-httplib holds one thread per SSE stream. Its pool size defaults to a value derived from `hardware_concurrency()` on the serving host (v0.67.0: base max(8, cores-1), growing to 4x base via `CPPHTTPLIB_THREAD_POOL_MAX_COUNT`; on the 8-core/16-thread laptop 15-60 threads), so 64-100 SSE streams exceed it on small hosts and queue at accept. Set both macros explicitly from the configured max streams. Slowloris, 100 MB default bodies, huge `max_tokens`/`n`/stop lists, and crafted chat templates (RCE or unbounded render) exhaust or crash the server ([api-and-serving](research/domains/api-and-serving.md), [security-and-supply-chain](research/domains/security-and-supply-chain.md)) | Security | 4 | 3 | 12 | Server behind the `HttpServer` interface. Pool sized from configured max streams; stream and connection caps (NFR-S20); full wait queue returns 503 + Retry-After (NFR-R10). Request limits and 8 MiB body cap (NFR-S19, SC14). Bind 127.0.0.1 by default (NFR-S12). Sandboxed template engine with step, output and time limits; template from the model only (NFR-S07, S08). Load test 1/10/50/100 streams in M2 | p99 TTFT jumps past the pool size. Thread count pinned at the cap. 413/400/503 counters spike. Render-time limit hit on a real model | Raise pool and cap, document the ceiling. Swap to an async server behind the same interface. Require a reverse proxy for public use. Built-in templates for supported families | Security | M2, M3 | - |
| RK-28 | **Private-repo CI budget runs out, and some features need a public repo.** GitHub Free gives $12 a month of Actions compute, about 2,000 Linux minutes; macOS costs $0.062/min, about 10x Linux ([licensing-and-maintainability](research/domains/licensing-and-maintainability.md)). A 3-OS matrix plus Rust plus fuzz plus the ROCm compile job on every push will exhaust it. Artifact attestations (NFR-S29) are free only for public repos; private repos need Enterprise Cloud ([security-and-supply-chain](research/domains/security-and-supply-chain.md)) | Cost | 4 | 3 | 12 | Linux on every push. Windows, macOS, arm64 and ROCm on PRs to main plus nightly. Path filters and concurrency cancel. ccache keyed on the lockfile. The laptop as a self-hosted Linux runner, only while the repo is private and only for `push` events on owner branches; remove it before going public (fork PRs would run code on the laptop). The owner decides public vs private before M1 closes (D5 says private "for now") | Billing page over 50% used by the 15th of the month. A job queued but not started because of the spending limit | macOS and Windows weekly only. Mark NFR-S29 "blocked while private" in the milestone write-up, not silently missed | Ops | M1 (CI), M5 (NFR-S29) | - |
| RK-29 | **The plan and tickets are written before the spike results.** In Phase 0b the milestone plan and tickets are drafted while spikes S1-S3 run. If a spike fails (old driver, slow dev loop, FlashInfer unusable, HIP compile breaks), M2 and M3 tickets rest on a false assumption. Nobody re-plans, or the re-plan becomes more doc work (RK-06). Partly happening: the spike code was built to the older S1-S3 definitions (see RK-33) | Plan | 4 | 3 | 12 | Every ticket whose scope depends on a spike carries `depends-on: S1/S2/S3`, with the pass and fail variants written in one line each. One re-plan check at Phase 0b close: tickets marked depends-on are edited, not rewritten. Every "unverified" fact that a Must or a gate rests on gets a check (K2, S1 or a named ticket) and a date; count the open "unverified" marks at each milestone close (WL-29) | A spike closes "fail" while M2 tickets still treat FlashInfer, CUDA 13 or a short GPU loop as given | Drop the dependent tickets to one-line placeholders and re-plan them at M1 close | Plan | 0b | S1, S2, S3 |
| RK-09 | **Hostile model files exploit our parsers.** Integer overflow in safetensors offsets or GGUF array lengths gives heap out-of-bounds and possibly RCE. A valid file can still carry huge dims, shapes that do not match the config, or a pathological `tokenizer.json` ([security-and-supply-chain](research/domains/security-and-supply-chain.md): the model file is "the biggest real risk"). v1 loads only pinned, SHA-256-checked Apache models, binds to localhost and is single-tenant, so L is 2 | Security | 2 | 5 | 10 | Strict readers with checked arithmetic and caps (NFR-S03, S05). libFuzzer with ASan/UBSan from M1 (NFR-S04). Config normaliser bounds every field and cross-checks tensor shapes before allocating. Pickle refused, no remote code (NFR-S01, S02). SHA-256 checked against the Hub | Fuzzer crash or sanitizer report. A new llama.cpp GGUF advisory not yet checked against our reader | Validate files in a child process (NFR-S06) before mapping. Disable GGUF loading (a Should, D15) until fixed | Security | M1 (safetensors), M4 (GGUF) | - |
| RK-24 | **A reused dependency has a CVE.** cpp-httplib had about 10 CVEs in a year; Jinja engines have had RCE and DoS CVEs. A FetchContent pin freezes a vulnerable copy and scanners may not see FetchContent deps. A CVE in some dependency during a 9-18 month build is near certain; a pin bump costs days (I2). Supply-chain compromise is split out to WL-27 ([security-and-supply-chain](research/domains/security-and-supply-chain.md), [licensing-and-maintainability](research/domains/licensing-and-maintainability.md), D21) | Security | 5 | 2 | 10 | Pin deps by hash, Actions by commit SHA, images by digest (NFR-S25, S26). Hand-kept dependency list checked against every `FetchContent_Declare` (NFR-S28). OSV-Scanner on the SBOM; high or critical blocks release (NFR-S27). No in-process TLS or compression. Release attestations (NFR-S29). Minimal CI token permissions | OSV or GHSA alert. Upstream release marked "security". Unexpected digest change. CI cross-check fails | Patch release within 7 days of a high or critical advisory (NFR-S27 blocks release until then). Local patch or swap behind the interface. Revoke, rebuild from known-good SHAs, publish a notice. vcpkg manifest if FetchContent tracking fails (allowed by D21) | Security | M1 (CI), M2-M3 (server) | - |
| RK-25 | **FlashInfer cannot be used from plain C++, or not on sm75.** It ships as a Python JIT/AOT library (TVM-FFI, prebuilt cubins); its README says "not all features are supported across all compute capabilities". Then prefill uses our own simple kernel, TTFT may miss NFR-P10, and chunked prefill waits on a paged prefill kernel ([feasibility §6 risk 3](research/feasibility.md#6-biggest-risks-and-how-each-is-reduced), [recommended-stack §6](research/recommended-stack.md#6-kernels-per-hardware), [memory-and-kv-cache](research/domains/memory-and-kv-cache.md), [scheduling-and-batching](research/domains/scheduling-and-batching.md)) | Technical | 3 | 3 | 9 | Spike S1 (half day, already built in `spikes/s1-flashinfer-t4`, header-only, pinned 0.7.5.post1; P1 (sm_75 compile and link) passed locally 2026-11-27; T4 run (P2-P6) not done): plain CMake build, per-op numeric check (paged decode, ragged prefill, our head dims and page size), per-op support table. FlashInfer only behind the attention backend interface, pinned (0.7.5.post1). One page-table builder and one correctness grid for every attention backend. Show the scheduler first on CPU and the fake runner | Headers pull in TVM-FFI or Python. Template instantiation needs the JIT generator. Numeric check fails only on sm75. Own prefill not passing the grid by mid-M3 | Own simple prefill becomes the NVIDIA default; report the gap (D10). FlashInfer only on sm80+ rentals. Separate prefill and decode steps on GPU, with the ITL cost reported. Later, vendor needed header-only kernels with Apache-2.0 credit | Build | 0b (decides), M3 | S1 |
| RK-32 | **CUDA Docker image cannot be published.** NVIDIA's container and CUDA licence terms were not read in full (PRD 18.3 Q6). D19 and MVP check 9 need a CUDA image at M3 (Must) | Dependency | 3 | 3 | 9 | Read the CUDA EULA redistribution attachment and the NGC/DLC terms before M2 closes. Base the image on `nvidia/cuda:*-runtime` (unverified that this clears it). Record the result in an ADR | Review not done by M2 close | Publish the Dockerfile and build script only. MVP check 9 uses an image built on the RunPod pod. Record it as a deviation | Ops | M2-M3 | - |

### Watch list (scored below the register's cut, or folded into a register risk)

These were found by the reviews but scored low, or are a part of a bigger register risk.
Rows scored 9 sit in the Medium band but are tracked here because their register risk
(the "Folded into" column) already carries the mitigation. Each row is checked at
milestone close.

| ID | Risk | L | I | Score | Mitigation in short | Folded into | Milestone |
|---|---|---|---|---|---|---|---|
| WL-01 | Preemption livelock, starvation, or CPU recompute thrash ([scheduling-and-batching](research/domains/scheduling-and-batching.md)) | 3 | 3 | 9 | Reject never-fit requests at admission; no-evict on CPU; cap preemptions per request | RK-01 | M3 |
| WL-02 | Engine hangs without crashing (deadlock, endless kernel, blocked SSE write) ([reliability](research/domains/reliability.md)) | 3 | 3 | 9 | Step heartbeat, soft and hard watchdog limits set from measured p99 step time (NFR-R33, R34) | RK-04 | M3 |
| WL-03 | Device OOM from unreserved workspace (cuBLAS, FlashInfer, graph pools) ([memory-and-kv-cache](research/domains/memory-and-kv-cache.md)) | 3 | 3 | 9 | Worst-case profile run before sizing KV; pre-allocate workspaces; `alloc_fail` injection | RK-04 | M2, M3 |
| WL-04 | Moved to the register as RK-30 (chat template differs from HF; impact raised to 4) | - | - | - | - | RK-30 | M1, M2 |
| WL-05 | Streaming detokenizer and stop strings break on UTF-8 or token boundaries ([model-formats-and-loading](research/domains/model-formats-and-loading.md)) | 3 | 3 | 9 | Property tests: stream equals full decode and is valid UTF-8; Tamil, Hindi, emoji fixtures | RK-19 | M1, M2 |
| WL-06 | CUDA graph replay with stale pointers or shapes ([vllm](research/engines/vllm.md)) | 3 | 3 | 9 | Fixed persistent buffers; graphs on/off identical; opt-in until proven | RK-21 | M4 |
| WL-07 | Upstream churn makes pins and baselines stale (vLLM every 2 weeks, ROCm 7.x to 10.x) ([feasibility §6 risk 8](research/feasibility.md#6-biggest-risks-and-how-each-is-reduced)) | 4 | 2 | 8 | Pin all, record in `environment.json`, re-check only at milestone close (NFR-SC35) | - | All |
| WL-08 | Bus factor of one: illness, exams, new job, laptop loss | 3 | 3 | 9 | Frequent pushes by the owner; current "next steps" note; CI is the source of truth | RK-02 | All |
| WL-09 | A future CUDA major drops Turing (sm_75) ([deployment-and-environments](research/domains/deployment-and-environments.md)) | 2 | 4 | 8 | Pin CUDA 13.x minor; sm_75 paths isolated in the ops registry | RK-26 | After M5 |
| WL-10 | Auth gaps: a new route ships without auth ([recommended-stack §11](research/recommended-stack.md#11-security)) | 2 | 4 | 8 | Deny by default; test lists every route and expects 401 | - | M2 |
| WL-11 | Wave32 RDNA never tested (MI300X is wave64) ([hardware-and-accelerators](research/domains/hardware-and-accelerators.md)) | 4 | 2 | 8 | No hard-coded warp size; "RDNA untested" in the matrix | - | After v1.0 |
| WL-12 | Rental prices rise or 24 GB card supply dries up ([hardware-and-accelerators](research/domains/hardware-and-accelerators.md)) | 2 | 3 | 6 | Two providers; any Ampere/Ada 24 GB card; price recorded per run | - | M3 |
| WL-13 | Sampler order or seeds differ from vLLM/HF ([inference-fundamentals](research/domains/inference-fundamentals.md)) | 2 | 3 | 6 | Match vLLM V1 order; chi-square tests; seeded batch-1 reproducibility | - | M1 |
| WL-14 | int8 KV quality loss larger than expected, not published anywhere ([memory-and-kv-cache](research/domains/memory-and-kv-cache.md)) | 2 | 3 | 6 | Perplexity, KL and same-top-token per KV type (NFR-P03); keep opt-in | - | M4 |
| WL-15 | Licence or terms change (dependency, NVIDIA DLC, RCCL, model terms such as Gemma or gated Llama) ([licensing-and-maintainability](research/domains/licensing-and-maintainability.md)) | 2 | 3 | 6 | CI licence check; Apache/MIT models only in CI and benchmarks; pins keep the checked licence | - | M1, M3 |
| WL-16 | Prefix cache leaks other users' prompts through TTFT timing ([security-and-supply-chain](research/domains/security-and-supply-chain.md)) | 2 | 3 | 6 | v1 documented single-tenant (NFR-S22); tenant salt in first block hash (NFR-S23) | - | M3 |
| WL-17 | Windows + CUDA build breaks unseen (built, never GPU-tested) ([deployment-and-environments](research/domains/deployment-and-environments.md)) | 3 | 2 | 6 | Compile job in CI; no Windows GPU claims | - | M5 |
| WL-18 | Local machine too small (about 14 GB RAM, AVX2 only) for HF reference runs and image builds. OLMoE-1B-7B is 13.8 GB in BF16, so its FP32 HF reference (about 28 GB) fits neither the laptop nor a 16 GB T4 ([model-architectures](research/domains/model-architectures.md)) | 3 | 3 | 9 | Tiny random-weight checkpoints; AVX-512 on CI runners; HF reference runs on Kaggle. M4 MoE HF reference logits generated once on a rented box or a large-RAM CPU instance and committed as fixtures | RK-03 | M1, M4 |
| WL-19 | CPU decode below 50% of STREAM bandwidth (NFR-P20) ([llama-cpp](research/engines/llama-cpp.md)) | 2 | 2 | 4 | Measure STREAM first; pinned threads; blocked weight layouts; CPU is the correctness reference, not the headline | - | M1 |
| WL-20 | Stale KV contents read across requests; debug fault-injection flags reach a release ([security-and-supply-chain](research/domains/security-and-supply-chain.md)) | 1 | 4 | 4 | Bounds-checked page tables; initcheck; compile-time guard on debug flags | - | M2, M3 |
| WL-21 | Credentials leak from rented pods or Kaggle notebooks: the HF token or a GitHub token on community-cloud hosts (third-party machines) or in notebook output | 2 | 4 | 8 | Fine-grained read-only HF token. No GitHub write token on any pod; pull results back with scp or Kaggle output, never push from the pod. Kaggle Secrets, never a token in a cell. Rotate tokens after each rental milestone | - | 0b |
| WL-22 | Competitor baselines cannot run, or are not comparable, on the reference GPUs: vLLM and SGLang need a CUDA 13 driver, and vLLM falls back to `TRITON_ATTN` on sm_75 ([vllm](research/engines/vllm.md), unverified). The 0b baselines (a D20 Must) may need a rental | 3 | 3 | 9 | Run the 0b baselines on a rented 3090 or 4090 if the Kaggle driver is below 580; record the driver and attention backend in the results JSON | RK-13, RK-08 | 0b |
| WL-23 | Work not backed up: all phase 0 work is committed locally (2026-11-27) but not pushed; it exists only on the laptop until the owner pushes | 3 | 3 | 9 | Commit and push to the private `origin` at the end of every working day (when the owner says so). A spike counts as done only once pushed | RK-02 | 0b |
| WL-24 | The load client is a bottleneck or cannot be installed: `vllm bench serve` needs a full vLLM install on the client; on Kaggle, client and server share the notebook's few vCPUs (count unverified), so NFR-P06 may fail | 3 | 3 | 9 | Client in its own venv on a separate rented CPU box, or on the laptop over an SSH tunnel. Run NFR-P06 first on every platform | RK-08 | 0b, M2 |
| WL-25 | Root .gitignore (Python template) ignores `lib/`, `lib64/`, `*.bin`, `target/`: C++ sources under a `lib/` dir or `.bin` test fixtures would silently stay out of git | 3 | 2 | 6 | Remove `lib/`, `lib64/` and `*.bin` from the Python block. CI fails if `git ls-files -oi --exclude-standard -- src tests` is non-empty | - | M1 |
| WL-26 | OpenAI SDK/API drift breaks the "official SDK suite passes" check (MVP check 3) | 3 | 2 | 6 | Pin the `openai` version in the SDK suite; re-check at milestone close (NFR-SC35) | WL-07 | M2 |
| WL-28 | Kaggle account restricted: scripted `kaggle kernels push`, binary datasets and internet-on GPU sessions (phone-verified) used as a dev loop could trip Kaggle's terms or abuse limits, and the free T4 is lost with no warning | 2 | 4 | 8 | Read the Kaggle terms and GPU/internet rules once during K2; stay within interactive-style use; keep a Modal/Colab path ready. Contingency: RK-13's rented-3090 path | RK-20 | 0b |
| WL-29 | Decisions rest on unverified facts: Kaggle driver, GCP T4 end date, cpp-httplib thread default, FlashInfer header-only on sm_75, MI300X prices, compute-sanitizer on Kaggle | 3 | 3 | 9 | Each fact a Must or gate rests on gets a check (K2, S1 or a named ticket) and a date; count open "unverified" marks at milestone close | RK-29 | 0b-M2 |
| WL-27 | Supply-chain compromise (split from RK-24): a pinned dependency, Action or image is replaced by an attacker. In March 2026 attackers rewrote 75-76 `trivy-action` tags | 1 | 5 | 5 | Pins by hash, SHA and digest (NFR-S25, S26); release attestations (NFR-S29); minimal CI token permissions. Contingency: revoke, rebuild from known-good SHAs, publish a notice | RK-24 | M1 |

## Top 3 project-killing risks and their checks

None of the built spikes S1-S3 tests a project-killer. Each has a fallback that is already
decided (D10 for FlashInfer, D13 for AMD, FCFS no-evict for the scheduler), so a fail changes
a default and does not stop the project. The first-weeks toolchain check (K3 in v1.2) fails
the same test: its fail mode (shared-lib C ABI shim, or Windows/macOS CI weekly) is decided,
so it is now the first M1 ticket, not a top-3 item. What can stop ULIE is the owner's pace
and deadline (RK-02, RK-05, RK-10, RK-11, RK-31), the remote GPU loop (RK-27), and doc-first
drift (RK-06), which is happening now. Phase 0b is time-boxed to 2 weeks (gate 2026-12-09).

These checks are defined here until [plan/milestones.md §4](design-history/milestones.md#4-spike-gates)
adopts them; after that, this table links there (RK-33).

| Check | Question | Risks | Why it could kill the project | Time-box | Pass means | Fail means |
|---|---|---|---|---|---|---|
| **K1** | **Owner pace against the owner's deadline.** First, the owner writes down a portfolio deadline and weekly hours, and the M1 agent budget is set (RK-31). Then two timed samples: (a) Claude writes one real M1 module in C++ (the strict safetensors reader, about 300 lines, plus tests); (b) the owner reviews the agent-written `spikes/s2-cuda-hip-one-source/kernels.cuh` (143 lines). For each, the owner writes an estimate, reviews line by line, answers the quiz and explains it back, and logs own hours, questions asked and quiz result. Agent sessions are logged per task. Project both paces onto M1-M3 | RK-02, RK-05, RK-10, RK-11, RK-31 | The bottleneck is review and understanding, not typing. Parsing code is the easiest kind, so (a) alone would not predict the pace on kernels and the scheduler, where RK-05 and RK-10 bite. Effort is 30-50 person-weeks; the MVP (M3) is about 18-29. The owner is job-hunting now (RK-11) | 2-3 days | The projected [minimum portfolio](#minimum-portfolio) date is no later than the written deadline. Sample (a) becomes the first M1 commit | Cut to the minimum portfolio and drop Shoulds from §17.10 first. Cutting a may-not-slip item needs an ADR amending §17.10 |
| **K2** | **Remote GPU dev loop, end to end** (absorbs S0). Can run today with the existing S1 scripts (`env_report.sh`, `run_on_gpu.sh`). Build on the laptop in a container whose glibc and CUDA match Kaggle's. Upload the binary as a Kaggle dataset and run it with a scripted `kaggle kernels push`. Time 5 edit-to-result cycles. Check compute-sanitizer and Nsight Systems. Record the driver. Compare one RTX 3090 rental loop. Read the Kaggle terms once (WL-28) | RK-27, RK-13, RK-20, RK-04 (sanitizer, NFR-R36) | Every M2-M5 kernel step pays this loop. A host build may not run on Kaggle's older glibc (unverified). No GPU run has happened yet | 1 day | Median loop <= 10 min; compute-sanitizer present; driver recorded and RK-13 re-scored | 10-20 min: budget a rental for kernel-heavy weeks. Over 20 min: fail, resize M2/M3. No sanitizer on Kaggle: change NFR-R36's verification by ADR (RK-27) |
| **DF** | **Doc freeze until the first commit under `src/`.** Allowed doc edits: K1/K2/S0-S3 results, fixes that resolve a contradiction (RK-33), and one-line backlog entries for new features. vLLM/SGLang parity items (RadixAttention as M4, overlap scheduler as M4) were meant to be one-line backlog entries; the PRD and ADR-0016/0017 were amended anyway on 2026-11-26 (a DF breach, recorded as D22) | RK-06, RK-12, RK-33, RK-07 | 29,431 doc lines (+4.8%, about 45 lines under the 5% cap) and 0 files under `src/`. Each review cycle and each parity proposal adds more | Until the first `src/` commit; trigger date 2026-12-09 | First `src/` commit by 2026-12-09 with docs under 29,476 lines (deletions and link replacements exempt) | Stop all doc work, including reviews, until K1 sample (a) is committed |

If Phase 0b runs past two weeks: finish K1 and K2 and keep DF. S1 still needs a result before
M1 (pass, or the failure documented, PRD 17.2 row 2); it is not skipped without an ADR. The
vLLM/llama.cpp baselines (PRD 17.2 row 3) either run on a rental within the 0b budget ($0-5)
or move to M2 close by ADR. They are never silently skipped.

### Minimum portfolio

One definition, used by RK-02, RK-11 and K1: M1 + M2 + the M3 Musts, which include every
"may not slip" item in [§17.10](prd/milestones.md#1710-what-may-slip-and-what-may-not)
(paged KV, continuous batching, prefix cache, OpenAI API, CPU image published, CUDA image
built and tested) and one benchmark report against vLLM and llama.cpp. Everything in the §17.10
slip table goes first. Any cut below this line needs an ADR amending §17.10. PRD §17.10 should
adopt this paragraph; then this section becomes a link (RK-33).

### First M1 ticket: toolchain (was K3)

Rust tokenizer shim as a static lib linked from CMake; ids match HF on the fixed corpus. Green
on Linux, Windows MSVC and macOS runners, with FetchContent pinned by hash. Record Actions
minutes used (RK-19, RK-28, RK-24 CI side, G-03, NFR-SC28). Fail: shared-lib C ABI shim, or
Windows/macOS CI weekly; record the deviation from G-03. Time-box 1 day.

### The built spikes S0-S3: kept, but demoted to tasks

Their definitions live in [plan/milestones.md §4](design-history/milestones.md#4-spike-gates), and the
code in `spikes/` matches that plan. Here is only their role in this register.

| Spike | Role now | Risks | Note |
|---|---|---|---|
| S0 (driver) | A 10-minute task inside K2 | RK-13 | `spikes/s1-flashinfer-t4/env_report.sh` exists; not yet run ([S1 doc](spikes/s1-flashinfer-t4.md) §8.2) |
| S1 (FlashInfer from C++ on sm_75) | Half-day task. Needs a result before M1 (PRD 17.2 row 2), but a fail is not a killer: "own prefill is the NVIDIA default; report the gap" (D10) | RK-25, informs RK-22 | Built against the header-only `include/flashinfer/attention/*.cuh` (0.7.5.post1), no TVM-FFI. P1 (sm_75 compile and link) passed locally on 2026-11-27; the T4 run (P2-P6) is not done ([S1 doc](spikes/s1-flashinfer-t4.md) §8) |
| S2 (one source, CUDA run + hipcc compile) | A task: P1-P2 passed locally. P3 (CUDA compile) and P4 (hipcc compile) did not run here; run them by GitHub Actions or Kaggle ([S2 doc](spikes/s2-cuda-hip-one-source.md) §7.1b, §7.1c, §7.2). Keep the lint and `vendor.h` rules | RK-16, RK-14 | It does **not** measure pace: its code was agent-written and no owner hours were logged. Pace is K1's job |
| S3 (paged KV + scheduler vs HF, CPU) | PASS on the laptop CPU, 2026-11-27 ([S3 doc](spikes/s3-paged-scheduler.md)). The Python engine is a reference oracle and trace generator for the C++ trace-replay suite (FR-S13). The design, invariants and trace files carry over; the code is not ported | RK-01 (algorithm only), RK-17 | Fork and copy-on-write were **not** tested (ref counts are always 1); ULIE-322a (E3.1) and 322b (E3.2) must test them (FR-D15). Python cannot show RK-01's real causes (double free, ref counts, use-after-free on cancel, int32 overflow). The C++ mitigation is the block manager under ASan/UBSan plus fuzzed trace replay at the start of M3 |

### Note: what the checks do not cover

RK-12 (review backlog) is handled by the sign-off dates, not by a check. K1 helps: it
produces the first `src/` commit and measures how fast the owner can review. RK-06 is now
covered by DF.

RK-03 (layout bugs, 16) is not a check because it needs no up-front answer, just a tool: an
"HF activation dump and compare" utility built at the start of M1. That one tool also
reduces RK-14 and RK-17.

## Risk to ticket map

Ticket numbers are `ULIE-` tickets in [plan/backlog.md](design-history/backlog.md). Spikes link to
their docs ([index](spikes/README.md)).

| Risk | Tickets | Spike |
|---|---|---|
| RK-01 | 301, 302, 304, 308b, 309, 310, 312, 320, 321, 322a, 322b | [S3](spikes/s3-paged-scheduler.md) |
| RK-02 | 136, 258, 336d, 435b, 535 (milestone closes) | - |
| RK-03 | 108, 121a, 121b, 122, 224, 402b, 404 | - |
| RK-04 | 249, 250, 251, 505a, 505b, 506, 507 | - |
| RK-05 | 136, 258 (pace check at close); §1 learning loop | - |
| RK-06 | 101 (first `src/` commit) | - |
| RK-07 | 534b (slip table), 136, 336d | - |
| RK-08 | 254, 255, 256, 336, 520 | - |
| RK-09 | 114b, 116a, 116b, 244, 418, 529b | - |
| RK-10 | §1 quiz rule; 136, 336d | - |
| RK-11 | 129, 255, 336b | - |
| RK-12 | - (sign-off dates) | - |
| RK-13 | 201, 207, 258 | [S1](spikes/s1-flashinfer-t4.md) (S0 part) |
| RK-14 | 225, 227, 251 | [S2](spikes/s2-cuda-hip-one-source.md) |
| RK-15 | 419, 420a, 420b, 421b, 424 | - |
| RK-16 | 208, 223, 512, 514 | [S2](spikes/s2-cuda-hip-one-source.md) |
| RK-17 | 108, 132, 139, 312 | [S3](spikes/s3-paged-scheduler.md) |
| RK-18 | 118a, 401 | - |
| RK-19 | 119a, 119b | - |
| RK-20 | 207, 434a, 434b, 513 | - |
| RK-21 | 221, 330, 414a, 414b, 436a, 436c | - |
| RK-22 | 222, 316, 316b, 414a, 518 | [S1](spikes/s1-flashinfer-t4.md), [S2](spikes/s2-cuda-hip-one-source.md) |
| RK-23 | 234, 243, 323 | - |
| RK-24 | 103a, 103b, 332b | - |
| RK-25 | 318, 319 | [S1](spikes/s1-flashinfer-t4.md) |
| RK-26 | 434a, 519 | - |
| RK-27 | 201, 207 | [S1](spikes/s1-flashinfer-t4.md) |
| RK-28 | 102, 207 | - |
| RK-29 | 202, 318 | [S1](spikes/s1-flashinfer-t4.md), [S2](spikes/s2-cuda-hip-one-source.md), [S3](spikes/s3-paged-scheduler.md) |
| RK-30 | 235, 236 | - |
| RK-31 | §1 one ticket per session; 136 | - |
| RK-32 | 331b | - |
| RK-33 | 139, 534a | - |

## Source finding IDs

The four reviews used temporary IDs. This table maps them to the register.

| Register | Source IDs |
|---|---|
| RK-01 | TR-01, RK-R2, RK-R6 |
| RK-02 | RSK-SP01 |
| RK-03 | TR-02, RK-R3 |
| RK-04 | RK-R1, RK-S2 |
| RK-05 | RSK-SP02 |
| RK-06 | RSK-SP03 |
| RK-07 | RSK-SP05 |
| RK-08 | RSK-SP06, RK-P4 |
| RK-09 | RK-S1, RK-S6 |
| RK-10 | RSK-SP09 |
| RK-11 | RSK-SP07, RSK-SP08 |
| RK-12 | RSK-SP04 |
| RK-13 | HCD-01, HCD-02 |
| RK-14 | TR-05 |
| RK-15 | TR-08 |
| RK-16 | TR-07, HCD-08, HCD-09, RK-R8 |
| RK-17 | TR-03 |
| RK-18 | TR-04 |
| RK-19 | TR-06, HCD-11, HCD-12 |
| RK-20 | HCD-03, HCD-06, HCD-07, HCD-21, RSK-SP10, RSK-SP11 |
| RK-21 | RK-P1 |
| RK-22 | RK-P2 |
| RK-23 | RK-P3, RK-S3, RK-S4 |
| RK-24 | HCD-14, HCD-15, HCD-16, RK-S5, RK-S8 |
| RK-25 | TR-09, TR-10, TR-11, TR-12, HCD-19, RK-P5 |
| RK-26 | Split from RK-20 (HCD-03) in the register review |
| RK-27 | Register review (new) |
| RK-28 | Register review (new) |
| RK-29 | Register review (new) |
| RK-30 | TR-14 (was WL-04) |
| RK-31 | Second review, 2026-11-26 (new) |
| RK-32 | Second review, 2026-11-26 (new) |
| RK-33 | Second review, 2026-11-26 (new) |
| RK-01 fork causes, RK-22 re-score, RK-11 re-score, DF | Third review, 2026-11-26 |
| WL-01 | TR-13, RK-R7 |
| WL-02 | RK-R4 |
| WL-03 | RK-R5 |
| WL-04 | TR-14 (now RK-30) |
| WL-05 | TR-15 |
| WL-06 | TR-16 |
| WL-07 | HCD-20, RSK-SP13 |
| WL-08 | RSK-SP12 |
| WL-09 | HCD-04 |
| WL-10 | RK-S7 |
| WL-11 | HCD-10 |
| WL-12 | HCD-05 |
| WL-13 | TR-17 |
| WL-14 | TR-18 |
| WL-15 | HCD-17, HCD-18 |
| WL-16 | RK-S9 |
| WL-17 | HCD-13 |
| WL-18 | HCD-22 |
| WL-19 | RK-P6 |
| WL-20 | RK-S10, RK-S11 |
| WL-21 | Register review (new) |
| WL-22 | Register review (new) |
| WL-23 to WL-26 | Second review, 2026-11-26 (new) |
| WL-27 | Split from RK-24 (RK-S5, RK-S8) |
| WL-28, WL-29 | Third review, 2026-11-26 (new) |

RK-P7 (grammar mask cost) is out of scope until structured outputs land after v1.0.

## Review notes

### v1.3 review (2026-11-26)

Two more adversarial reviews (top 3, and the whole register) applied on 2026-11-26 (v1.2 to
v1.3). Facts re-checked the same day: `docs/**/*.md` was 29,065 at review time and 29,431
after this edit and the parallel PRD/ADR amendment; `src/` does not exist; the S1 local log ends at the image pull.

#### Changes made (v1.3)

| Area | Change |
|---|---|
| Top 3 | K1 (sharpened), K2 (run now, three-tier thresholds), DF doc freeze (new). K3 becomes the first M1 ticket: its fail mode is decided, the same test that demoted S1-S3 |
| Minimum portfolio | One definition, consistent with §17.10's may-not-slip list. RK-02, RK-11 and K1 link to it. The v1.2 K1 fail text (prefix cache and Docker after the MVP) broke §17.10 and is gone |
| K1 | Owner deadline, weekly hours and M1 agent budget written first; second sample is a CUDA kernel review (`kernels.cuh`); agent sessions logged |
| RK-11 | L3 to L4, score 20 (owner is job-hunting). Moved up |
| RK-22 | L3 to L4, score 16. NFR-P07 covers REF-T and REF-L. Batch-1 GEMV/launch analysis; graphs non-slippable if non-GEMV share > 20%; ADR rule if missed |
| RK-33 | I2 to I3, score 15: PRD 17.2 and plan §4 make S1 and the baselines M1 blockers. S1 is no longer called optional; baselines get a time-box rule |
| RK-01 | Copy-on-write fork cause (FR-D15/FR-S19, Must), share-full-blocks rule, ref-count invariant, fork tests in the M3 suite (S3 did not test forks) |
| RK-03, RK-17 | Long-context and boundary fixtures. RK-17 quarantine policy made concrete |
| RK-04, RK-10, RK-12, RK-13, RK-21, RK-27 | Restart trigger and equal-size swap; stricter review warning (core PRs, 80%); post-2026-12-05 re-score; driver re-score rule fixed (no jump to L5); overlap scheduling behind a flag with stale-token tests; 10-minute warning and laptop nvcc OOM cap |
| RK-06, RK-07 | Current line count, deletion exemption, DF. Parity items are M4 Shoulds (E4.10), recorded as D22 |
| RK-16, RK-23, RK-25 | Sanitizer wording matches NFR-R36; cpp-httplib default stated as derived from the serving host; S1 "likely PASS" replaced by "not yet run" |
| WL-23, WL-28, WL-29 | WL-23 now folds into RK-02 (WL-08 was itself a watch row) and notes the uncommitted PRD amendment. New: Kaggle account restriction (into RK-20); decisions on unverified facts (into RK-29) |

#### Rejected or changed points (v1.3)

| Point | Why |
|---|---|
| "Parallel sampling (n > 1) with copy-on-write is missing" / "FR-D15 is a Should" | Out of date. The uncommitted 2026-11-26 PRD amendment already made FR-D15 a Must at M3 and added FR-S19 (sequence group), FR-S20 (beam search, Should, M4) and FR-K19. The register now treats forks as RK-01's normal case. RK-07 notes the swap for that growth is not yet recorded |
| Define the minimum portfolio in PRD §17.10 or plan §3 now | Deferred by DF: defined once on this page, consistent with §17.10. Moving it into §17.10 is an open item |
| Reuse ID K3 for the doc freeze | Rejected (RK-33): K3 keeps its meaning as "toolchain, now the first M1 ticket"; the freeze is DF |
| RK-23: "about 32 threads" | Replaced; the max(8, cores - 1) formula is from memory of recent cpp-httplib versions and is marked to confirm in the pinned source |
| RK-06 count 29,065 | Re-measured after this edit as 29,431 with the same command (+4.8%); the newer number is used. The cap is nearly reached, so DF starts now |

#### Open items to re-check before commit (v1.3)

- `docs/spikes/s1-flashinfer-t4.md`: done. §8.1 now holds the P1 results (checked again on 2026-11-27).
- PRD §17.10 should adopt the [minimum portfolio](#minimum-portfolio) paragraph; plan §4 should
  adopt K1, K2, DF and the first M1 ticket (RK-33).
- The 2026-11-26 parity amendment (FR-D15 to Must, FR-S19, FR-S20) needs an equal-size Should
  moved out of M3/M4, recorded by ADR (RK-07), or an owner note that none is needed.
- PRD 17.2 rows 2-3 and plan §4 "S1 gates M1 start": now matched by the K-section text above.

### v1.2 review (2026-11-26)

Two adversarial reviews were applied on 2026-11-26 (v1.1 to v1.2): one of the top-3 spikes,
one of the whole register. Facts were re-checked on the same day.

#### Changes made (v1.2)

| Area | Change |
|---|---|
| Top 3 | Replaced the S1-S3 spike table with three project-killer checks: K1 owner review-and-explain throughput, K2 remote GPU loop (absorbs S0), K3 first-weeks toolchain (was S4). S0-S3 kept as tasks, with their definitions owned by plan/milestones.md §4, which the built code matches |
| Spike links | `spikes/README.md` link removed; the header and top-3 section link to plan/milestones.md §4. Spikes now run "before the work they protect", not all before M1, so S3's timing follows the plan (after E1.6) |
| S3 | No longer claims its code "carries into M1/M3 tickets". The Python engine is an oracle and trace generator; RK-01's C++ check is ASan/UBSan plus fuzzed trace replay at M3 start |
| Spike column | RK-02, RK-05, RK-10, RK-11, RK-31 now point at K1; RK-27, RK-13 at K2; RK-19 at K3; RK-06 at K1-K3. RK-21 no longer claims S3 measures host cost |
| RK-31 (new, 15) | Dependence on an AI coding agent: pace data, usage cap, faster doc and understanding drift |
| RK-32 (new, 9) | CUDA Docker image licence terms not yet read |
| RK-33 (new, 10) | Planning docs contradict each other; one owner per fact |
| WL-23 to WL-27 (new) | Untracked work not backed up; load-client bottleneck; .gitignore hides `lib/` and `*.bin`; OpenAI SDK drift; supply-chain compromise (split from RK-24) |
| RK-10 | L3 I5 = 15 to L4 I4 = 16. Concrete quiz rule and early warnings |
| RK-09 | L3 to L2, score 10 (pinned, checked Apache models; localhost; single tenant) |
| RK-24 | Split: CVE stays RK-24 at L5 I2 = 10; compromise moves to WL-27 (L1 I5 = 5). Contingency: patch within 7 days |
| RK-26 | L4 to L3, score 12 (Kaggle following the GCP date is unverified). REF-T defined as "cheapest Tier 1 GPU with >= 16 GB" |
| RK-06 | Doc size corrected to 28,072 lines (measured 2026-11-26). Dated early warning: gate 2026-12-09, 5% growth cap |
| RK-01, RK-04, RK-05, RK-12 | Exact soak metric (NFR-R37), restart thresholds (NFR-R06), owner-hours pace rule, sign-off dates 2026-11-28 and 2026-12-05 |
| RK-13 | Marked as a 5-minute check; re-score at once to 1 or 5 after it runs |
| RK-16, RK-20, RK-27, RK-28 | ROCm compile fallback on the laptop; ADR for the AMD deviation and a proposed $250 GPU cap; glibc-matched builds and the NFR-R36 ADR; self-hosted runner rules |
| RK-22, RK-23 | NFR-P08 shown as a Should; NFR-R10 vs NFR-S20 split correctly |
| RK-08 | Core count fixed: 16 logical CPUs (`nproc`) |
| RK-29 | Marked partly happening (spike drift) |
| Order | Re-sorted by score, then impact, then ID |

#### Rejected or changed points (v1.2)

| Point | Why |
|---|---|
| Rewrite risks.md's spike table as S0-S3 plus an "S1b" loop item (register review B1) | Partly taken: S0-S3 now follow the plan, by link. But the loop timing is folded into K2, together with the driver and sanitizer checks, rather than a fourth S-ID. The top-3 review's point that S0-S3 are not project-killers wins |
| Rename the checks S1-S3 | Rejected. The S-IDs already mean the built spikes in the plan, D10 and NFR-P11. New IDs (K1-K3) avoid a third meaning (RK-33) |
| Use "RK-24a / RK-24b" | Used RK-24 for the CVE row and WL-27 for the compromise row; one ID scheme |
| RK-32 in the ADR as "ADR-0022" | ADR-0022 already exists. The text says "an ADR" |
| $250 GPU cap as a fixed rule | Kept as a proposal for the owner to confirm; the number is the reviewer's, not measured |
| RK-06 baseline 26,999 lines | Re-measured on 2026-11-26 as 28,072 (same command); the newer number is used |
| "docs/spikes/ holds only s2" | Out of date: docs/spikes/ now also has s1-flashinfer-t4.md |

#### Open items to re-check before commit

- plan/milestones.md §4 and §5 (E0.2, E0.3, E0.5), mvp.md §6 and docs/spikes/ still describe
  S0-S3 as the Phase 0b gate. Add K1-K3 there, then shorten this page's table to a link (RK-33).
- PRD 18.1 row 9 and DP-05 (prd/deployment.md) still name tokenizers-cpp as the fallback.
  Align with RK-19 (separate shared-lib C ABI shim, then `llama_vocab`).
- PRD 18.3 #21 is closed for core count (fixed 2026-11-27); CLAUDE.md still says "6-core" (owner to edit); `nproc` gives 16.
- The 2026-11-24 open item about the PRD anchors is closed: PRD v1.0 is committed and the
  §17.9, §17.10 and §17.11 anchors resolve.

### v1.1 review (2026-11-24)

An adversarial review of the top-3 spikes and a full register review were applied on
2026-11-24 (v1.0 to v1.1).

#### Changes made (v1.1)

| Area | Change |
|---|---|
| RK-01 | Early warning now cites the RK-17 tolerance (RK-11 was the wrong row). Contingency states the concurrency claim exactly |
| RK-02 | Mitigation and early warning now compare against stated weekly hours and a calendar target |
| RK-05 | Removed the reference to open question "Q12", which exists in no other doc. Owner records C++/CUDA experience before M1; S2 measures pace |
| RK-06 | L 4 to 5 (it says "already happening"), score 20. Doc size corrected to about 16,000 lines. Contingency made concrete |
| RK-08 | Spread threshold set to 5% CV over 3 runs. Mitigation records competitor attention backend and driver |
| RK-11, RK-12 | Calendar windows per milestone; sign-off window defined as 7 days with "accepted by default" recorded |
| RK-13 | L3 I4 to L4 I3 (score stays 12). Added the baseline effect (vLLM, SGLang need CUDA 13), the cuda-compat note and the P100 warning |
| RK-14 | Spike changed from S1 to S2, which now runs the FP16 kernel on the T4 |
| RK-19 | Contingency no longer switches to tokenizers-cpp, which wraps the same Rust crate. Fallback spike S4 added |
| RK-20 | MI300X sellers corrected (one confirmed, two unverified, possible free credits). The T4 end date moved out to RK-26 |
| RK-24 | L 4 to 5, score 15 |
| RK-26 to RK-30 | New: T4 end date (16), GPU dev loop (16), CI budget and private repo (12), plan written before spike results (12), chat template promoted from WL-04 with I4 (12) |
| Register order | Re-sorted by score, then impact, then ID |
| Watch list | Heading fixed; "Folded into" column added for the score-9 rows. WL-18 raised to I3 (OLMoE FP32 reference does not fit). WL-21 (credentials) and WL-22 (baselines) added |
| Spikes | S1 is now the GPU dev loop and driver check, with FlashInfer as an optional half-day add-on. S2 is now a timed vertical slice (safetensors to an RMSNorm CUDA kernel on the T4) plus a hipcc compile. S3 is kept but time-boxed to 4 days as the first M3 slice. S4 tokenizer shim is the fallback. The cut rule now keeps the loop and pace measures |
| Scoring note | Scores are stated as current (after mitigations already in the plan) |
| Source table | The WL row is split into one row per ID |

#### Rejected or changed points (v1.1)

| Point | Why |
|---|---|
| Rename the spikes to S1', S2' | Kept the IDs S1-S3. D10 and NFR-P11 tie FlashInfer to "spike S1", so S1 keeps the FlashInfer question (as an add-on) and only its main question changes |
| Drop S2's HIP question | Kept as a one-hour compile step inside S2. It is the cheapest early answer to D12 |
| RK-20b as a split ID | Used the next free ID, RK-26, to keep IDs simple |
| RK-27 scored L4 I3 = 12 | Scored I4 = 16 instead. A slow loop slips milestones (the I4 definition) and multiplies RK-02 and RK-05, the adversarial review's main point |
| Promote all score-9 watch rows | Option (a) chosen: they stay on the watch list with a "Folded into" column, except WL-04, which was promoted |
| P100 early warning as stated | Kept, but noted that a secondary source says Kaggle retired the P100 on 2026-09-15 (unverified) |
