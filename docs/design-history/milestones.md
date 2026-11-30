> **Superseded on 2026-11-30 by [docs/plan/](../plan/README.md) (decisions D25, D26).** Kept as history; do not update. M1-M5 now live on as the long-term [plan/roadmap.md](../plan/roadmap.md); the December dates are in [plan/timeline.md](../plan/timeline.md).

# Milestone plan: M0 to M5 and after v1.0

**Status:** v1.0 draft, 2026-11-24, updated 2026-11-26 (ticket backlog; mini-SGLang items), pending owner review · **Built from:**
[PRD 17. Milestones](../prd/milestones.md) (exit criteria), [PRD 4. Scope and phases](../prd/scope-and-phases.md),
[nfr.md](../nfr.md), [architecture v1.0](architecture.md), [ADRs](../adr/README.md),
[feasibility](../research/feasibility.md) §5-§7, [recommended stack](../research/recommended-stack.md),
[decisions D8-D21](../decisions.md), [benchmark protocol](benchmarking.md) · **Companions:** [mvp.md](mvp.md), [backlog.md](backlog.md) (tickets)

This is the build plan. It turns the PRD's milestone gates into **versions, epics and spikes**. It
owns no requirement IDs. Exit criteria are copied in short form from [PRD 17](../prd/milestones.md);
the PRD text wins if the two differ. Epic IDs (E1.1 and so on) are plan labels, not requirements.
The work inside each epic is split into tickets of at most 2 days in [backlog.md](backlog.md).

## 1. Rules for this plan
| Rule | What it means | Source |
|---|---|---|
| Steps, not dates | A milestone closes when its exit checks pass. Effort and cost are estimates | [PRD 17.1](../prd/milestones.md) |
| First milestone decides | Every Must row whose "first milestone" is Mx is in Mx's exit checks, named here or not | [PRD 17.1](../prd/milestones.md) |
| Spikes gate risky work | A spike is throwaway code that answers one question. Its result is written down before the work it gates starts | [feasibility §6-§7](../research/feasibility.md) |
| CPU first, then free T4, then rent | Rent only for what a T4 cannot show: BF16, FlashInfer fast paths, FP8, AMD, headline runs | [feasibility §5](../research/feasibility.md) |
| One ticket at a time | Each ticket in [backlog.md](backlog.md) is one Claude Code session and ends in one commit the owner approves. Each version ends with its write-up (section 2) | Owner's working rules ([CLAUDE.md](../../CLAUDE.md)) |
| Slips are written down | A Should may slip to v1.x with a reason in the write-up; a Must may not slip without a new decision (D22+) | [PRD 4.8, 4.9](../prd/scope-and-phases.md) |

## 2. Learning loop (every ticket and version)
Every ticket runs steps 1-3, 6 and 7. The last ticket of a version also runs steps 4 and 5. Nothing is committed until step 7.

| Step | Output | Who |
|---|---|---|
| 1. Learn | Short concept note in plain English, with a 3-5 question quiz (for example "why is decode memory-bound?") | Claude writes, owner answers |
| 2. Test first | Tests that state "done": golden outputs, CPU-twin grids, negative cases | Claude writes, owner reviews |
| 3. Build | Smallest code that passes the tests; modern C++ explained as it comes up (RAII, move, light templates) | Claude writes, owner reviews |
| 4. Measure | Numbers by the [benchmark protocol](benchmarking.md), saved under `results/` with versions and environment | Claude runs, owner checks |
| 5. Write up | Problems hit, decisions and trade-offs, **what did not work**, numbers (misses included) | Claude drafts, owner edits |
| 6. Review | Owner approves or sends back | Owner |
| 7. Commit | One commit per ticket (`ULIE-nnn: ...`), plain message, detailed body | Owner says when |

At each **milestone** close, the loop adds the checks in [PRD 17.9](../prd/milestones.md): CI green
on all Tier 1 and 2 CPU platforms, sanitizers clean, accuracy gate, toolchain facts re-checked (from
M2), regression budget (from M2), load-test gates (from M3), and an optional public post.

## 3. Phases and milestones at a glance
| Stage | Milestone | Versions | Goal | Hardware | Effort (est.) | GPU cost (est.) |
|---|---|---|---|---|---|---|
| Research | **M0** (done) + phase 0b gate | - | Research, decisions, ADRs, architecture, NFRs, PRD; spikes S1-S3 and baselines | Laptop; Kaggle T4; 2-4 h RTX 4090 | 1-2 weeks (0b) | $0-5 |
| Foundation | **M1** | v0.1-v0.3 | Correct model on CPU, CI, supply chain | Laptop (8-core/16-thread AVX2, Ryzen 7 7735HS, ~14 GB); free CI runners | 4-6 weeks | $0 |
| Core features | **M2** | v0.4-v0.6 | CUDA on T4, HIP compile, OpenAI API | Kaggle T4 (free) | 6-9 weeks | $0 |
| Performance | **M3 (MVP)** | v0.7-v0.10 | Paged KV, batching, prefix cache, Docker, first report | Kaggle T4; rented RTX 3090/4090, L4 | 8-14 weeks | ~$35-60 |
| Performance (cont.) | **M4** | v0.11-v0.14 | More models, GGUF, quantization, graphs | Kaggle T4; rented RTX 4090/L4 | 6-10 weeks | ~$10-20 |
| Production | **M5 (v1.0)** | v0.15-v1.0 | AMD, worker mode, headline numbers, release | Rented MI300X ($2.39/h), RTX 4090/L4, ~5 h H100; free CI | 6-11 weeks | ~$50-85 |
| Breadth and polish | **after v1.0** | v1.x | TP, hybrid attention, speculative decoding, structured outputs | Kaggle 2x T4; optional rentals | Not estimated | $0-40 optional |
| | **Total M1-M5** | | | | **~30-50 weeks** | **~$100-170** |

The "Stage" names are plan labels only. The brief's phases and the research "Phase 1-5" labels used
by the ADRs and architecture.md number things differently; [PRD 4.7](../prd/scope-and-phases.md#47-mapping-the-briefs-six-phases)
maps both to M1-M5.

**Ticket estimate.** The sized backlog ([backlog.md §3](backlog.md)) is larger than the table
above: M1 ~58 days (~11.6 weeks), M2 ~75 (~15), M3 ~72 (~14.4), M4 ~68 (~13.6), M5 ~48.5 (~9.7),
**~321.5 days (~64 weeks) in total**. The owner decides whether to raise the estimates, move the
first milestone of some Must rows, or cut Should work (backlog open point O-1). Until then both
numbers stand.

Effort and cost follow [PRD 17.11](../prd/milestones.md), our split of the per-phase estimates in
[feasibility §5, §7](../research/feasibility.md). Prices were checked 2026-11-24 and move daily.
Phase names follow the task brief (foundation, core features, performance, production, breadth and
polish); M3 and M4 together are the brief's "performance engine" phase
([PRD 4.7](../prd/scope-and-phases.md)).

## 4. Spike gates
Spikes run before the work they protect. A spike passes, or fails **with the failure written down
and the fallback chosen**. Both outcomes close the gate.

| Spike | Question | Where | Done when (pass) | If it fails | Gates | Cost | Source |
|---|---|---|---|---|---|---|---|
| **S0** (driver check, part of S1) | Can the free T4 run a CUDA 13 build? | Kaggle T4 and Colab T4, first session | `nvidia-smi` output (driver and CUDA version) and `nvcc --version` committed to the [hardware note](../research/domains/hardware-and-accelerators.md); CUDA 12 vs 13 build choice recorded. CUDA 13 needs driver **≥ 580** | Primary GPU build becomes CUDA 12.x for the T4; try `cuda-compat`; cheap rented 3090 as fallback (NFR-SC34) | M2 GPU work (E2.1) | $0 | [feasibility risk 2](../research/feasibility.md), [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| **S1** | Can FlashInfer be called from plain C++ (CMake + nvcc, no Python, no TVM-FFI at run time) on sm_75? | Kaggle T4 | FlashInfer decode and prefill headers compile in a small CMake project, run a paged decode and a prefill call, and match a CPU reference within FP16 tolerance; build steps and pinned version written down | Own paged decode and own simple prefill become the NVIDIA default (already Must); FR-G11 dropped from M3; gap reported honestly | M1 start ([PRD 17.2](../prd/milestones.md)); FlashInfer path in E3.3 | $0 (~6 h Kaggle) | [D10](../decisions.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [feasibility risk 3](../research/feasibility.md) |
| **S2** | Does one kernel source build and pass for CUDA and compile for HIP? | Kaggle T4 (CUDA run); ROCm dev container with `hipcc` in a GitHub Actions job (compile only); MI300X run optional | One source of RMSNorm and a small paged decode attention kernel, using one `gpu_*` wrapper header, no inline PTX, no literal warp size: passes its CPU-twin grid on the T4 and compiles with `hipcc` for gfx942. Optional: same grid passes on a rented MI300X (≤ 1 h, ~$2.40) | Record which constructs broke HIP; fix the wrapper-header rules before E2.2; if hipcc cannot be run in CI, run it in a rented ROCm pod at M2 close | E2.2, E2.3 (M2 kernels) | $0 (optional ~$2.40) | [D12](../decisions.md), [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md), [feasibility risk 5](../research/feasibility.md) |
| **S3** | Do a paged KV block manager and a token-budget scheduler keep outputs identical and give real throughput gains? | Laptop CPU; ran on 2026-11-27 with the HF Python model; passed | (a) With a tiny-random Llama-layout model (FR-M41), greedy output with paging + continuous batching + chunked prefill + recompute preemption is **token-identical** to HF `transformers` for every request in a mixed trace. (b) With a fake runner (step time = fixed + per-token cost), batching 32 requests gives ≥ 3x the throughput of one-at-a-time, and 1 request alone is no more than 5% slower. (c) Block accounting invariant holds after every step under a fuzzed trace | Redesign the scheduler-to-KV interface (FR-S11) on CPU before any GPU rental; record what was wrong | M3 start (E3.1, E3.2) | $0 | [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md), [scheduling-and-batching](../research/domains/scheduling-and-batching.md) |

Notes:
- The PRD's phase 0b gate ([PRD 17.2](../prd/milestones.md)) names S0/S1 and the baselines as
  blockers for M1. S2 and S3 are added by this plan; they do not block M1, only the epics named.
- If local Docker is not usable on the laptop, the S2 HIP compile runs in GitHub Actions (free).
- S3's tests and fake runner are kept and grow into the trace-replay suite (FR-S13).
- [risks.md](../risks.md#top-3-project-killing-risks-and-their-checks) adds K1 (owner pace), K2 (remote GPU loop, absorbs S0)
  and DF (doc freeze until the first `src/` commit) as checks before M1; treat them as gates too.
- Spike docs, status, hardware and risk IDs: [spikes/README.md](../spikes/README.md). Status on
  2026-11-27: S1 P1 (local compile) passed, T4 run not done; S2 P1-P2 passed, P3-P6 not run;
  S3 passed on CPU (it used the HF model in Python, so it did not wait for E1.6).

## 5. Milestones in detail

### M0: Research and phase 0b gate
**Goal:** know what to build and close the unknowns that research could not close on paper.
**Status:** research done (commit `20b5341` and later); decisions, ADRs, architecture, NFRs done;
PRD in review; phase 0b open.

| Item | Exit criterion | Source |
|---|---|---|
| Research | 15 domain notes, 5 engine teardowns, stack and feasibility committed | [research/README.md](../research/README.md) |
| Decisions | D8-D21 recorded; ADR-0001 to ADR-0022 written | [decisions.md](../decisions.md), [adr/](../adr/README.md) |
| S0 + S1 | Driver version recorded; FlashInfer spike passed or failure written down | Section 4 |
| Baselines | vLLM and llama.cpp results JSON for Qwen3-0.6B and Qwen2.5-1.5B on Kaggle T4 and laptop CPU, versions pinned | [PRD 17.2](../prd/milestones.md) #3, [D20](../decisions.md) |
| Owner review | D8-D21, ADRs, architecture, NFRs, PRD and this plan signed off | [PRD 17.2](../prd/milestones.md) #4 |

**Hardware:** laptop; Kaggle T4; 2-4 h RTX 4090 for baselines that need BF16. **Cost:** $0-5.

| Epic | Title | Scope |
|---|---|---|
| E0.1 | Research and design docs | Domain notes, teardowns, decisions, ADRs, architecture, NFRs, PRD (done except owner review) |
| E0.2 | T4 driver check and S1 | `nvidia-smi` on Kaggle and Colab; FlashInfer-from-C++ spike on sm_75 |
| E0.3 | S2 kernel portability spike | One RMSNorm + paged decode source: pass on T4, compile with hipcc; optional MI300X run |
| E0.4 | Competitor baselines | Pinned vLLM and llama.cpp runs on Kaggle T4 and laptop CPU with the pinned `vllm bench serve` client |
| E0.5 | S3 scheduler spike | Paged block manager + token-budget scheduler on CPU; HF-identical output; fake-runner throughput (ran on 2026-11-27 with the HF Python model; passed) |

### M1: Foundations on CPU (stage: foundation)
**Goal:** `ulie generate` on the laptop gives the same greedy text as Hugging Face for Qwen3-0.6B.
**Versions:** v0.1 (build, CI, safetensors, registry), v0.2 (tokenizer), v0.3 (forward pass, sampling, CLI, measurement).
**Hardware:** laptop CPU; free GitHub runners (Linux x86-64 and arm64, Windows x64, macOS arm64). **Cost:** $0.

**Requirement IDs (Must unless marked):** FR-M01, M05 (`default`), M06, M20-M22, M24, M26, M30-M34, M40, M41, M44, M50-M53, M70; FR-M12, M56 (Could);
FR-D01-D04, D06, D07; FR-G01, G02, G04 (CPU); FR-K10 (spec); FR-E04 (CPU); FR-A38, A40, A42;
BC-01, BC-03, BC-04, BC-07 (CPU), BC-09, BC-10, BC-13 (cpu, auto), BC-16 (CPU), BC-18, BC-19, BC-25 (CPU rows); BC-02 (Should);
AR-01 to AR-06, AR-12 to AR-14, AR-21 to AR-23; UC-01, UC-08, UC-09, UC-12, UC-17, UC-19; G-01, G-02, G-03, G-06, G-07, G-09 (M1 parts);
DP-01 to DP-05, DP-07, DP-16, DP-19, DP-22, DP-45 to DP-50, DP-52, DP-53, DP-64 to DP-69;
TB-01 to TB-04, TB-07, TB-09, TB-10, TB-12, TB-14, TB-23, TB-24, TB-28;
NFR-P01-P04, S01-S04, S09, S10, S24-S28, LG01-LG03, LG16-LG18, LG20, M02, M14, R01, R35, SC26, SC28, SC33; NFR-P20, P30, LG04 (Should).
(FR-M23, FR-A39 and FR-A43 are Removed rows. The full Must → ticket map is [backlog.md §9](backlog.md).)

**Exit criteria** (short form of [PRD 17.4](../prd/milestones.md) and [PRD 4.5 M1](../prd/scope-and-phases.md)):
| # | Criterion | Measure |
|---|---|---|
| 1 | CI green on Tier 1 and all Tier 2 CPU platforms | 4/4 runner jobs pass on every push |
| 2 | Dependencies and Actions pinned by hash; SBOM, licence check, OSV-Scanner run | CI checks pass; SBOM file in build output |
| 3 | Safetensors reader strict and fuzzed; pickle refused; `repo@commit` + SHA-256 | Fuzz job runs; 100% of malformed corpus rejected |
| 4 | Qwen3-0.6B loads through registry and normaliser | Integration test passes |
| 5 | Token ids identical to HF on the test corpus | 0 mismatches |
| 6 | CPU greedy matches HF; logprobs within tolerance | ≥ 99% greedy match at batch 1 (NFR-P03) |
| 7 | `ulie generate` with flags, env, YAML; precedence; unknown keys fail | CLI tests pass |
| 8 | JSON Lines logs with required fields; no secrets | Log schema and grep tests pass |
| 9 | Memory estimate printed before load; too-big model exits cleanly | Test passes |
| 10 | Host code clean under ASan, LSan, UBSan | Sanitizer job green |
| 11 | Metrics registry exists; vendor headers isolated (NFR-M02, M14) | Unit tests; include/grep check |
| 12 | Architecture rules AR-01 to AR-06, AR-12 to AR-14, AR-21 to AR-23 hold | Include/grep checks and unit tests |
| 13 | First CPU decode number as % of measured STREAM bandwidth on REF-C | Result committed under `results/` |
| 14 | Write-up committed; owner sign-off | Review |

| Epic | Title | Scope |
|---|---|---|
| E1.1 | Build, CI and supply chain | CMake presets, GoogleTest, FetchContent pinned by hash, CI on 4 CPU platforms, Actions by SHA, SBOM + licence + OSV checks, sanitizer job, vendor-header and no-Python checks, fresh-clone/offline/no-Python builds, licence and repo hygiene, support matrix CPU rows (NFR-SC26, SC28, SC33, S25-S28, R35; AR-01, AR-02, AR-13, AR-22; DP-01 to DP-05, DP-07, DP-16, DP-64 to DP-68; BC-25) |
| E1.2 | Core types, backend interface and CPU backend | Tensor view and dtypes, `Device`/`Buffer`/`Stream`, `DeviceCaps`, ops registry fixed at load, CPU reference kernels + AVX2, oneDNN/OpenBLAS GEMM, metrics registry interface (FR-G01, G02, G04; BC-01, BC-03, BC-04, BC-18, BC-19; AR-03, AR-04; NFR-M02, M14) |
| E1.3 | Weight loading | `WeightSource`, strict mmap safetensors reader with sharded index, libFuzzer target, malformed corpus, pickle refusal, `repo@commit` + SHA-256 (FR-M30-M34; NFR-S01-S04, S09, S10; AR-06) |
| E1.4 | Model registry and Qwen3 | Architecture registry, config normaliser, Llama-layout block (RMSNorm, RoPE, GQA, SwiGLU, QK-norm), per-layer cache spec, `generation_config.json`, golden and tiny-random tests (FR-M01, M05, M06, M20-M22, M24, M26, M40, M41, M44; FR-K10 spec) |
| E1.5 | Tokenizer shim | Rust `extern "C"` shim over HF tokenizers (Rust crate `tokenizers = "=0.23.2"` (crates.io latest stable, 2026-09-03; 0.23.3 was Python-only)), `Tokenizer` interface, golden-id corpus, builds on all CI runners (FR-M50-M53) |
| E1.6 | Decoding on CPU | Prefill and decode loop, sampler (greedy, temperature, top-k, top-p, min-p) in one documented order, seeded per-request RNG, stop tokens and stop strings (FR-D01-D04, D06, D07; FR-M70) |
| E1.7 | CLI, config and logs | `ulie generate`, `ulie info` (+ `--json`), `ulie bench`; flags > env > YAML > defaults; unknown keys fail; exit codes; JSON Lines logs; memory estimate before load (FR-A38, A40, A42; BC-09, BC-10, BC-13; NFR-LG01-LG03, LG16-LG18, LG20, R01, S24) |
| E1.8 | Honest measurement setup | Test infrastructure and traceability, `results/` layout, accuracy gate, STREAM bandwidth probe, roofline script, first REF-C numbers (NFR-P01-P04; TB-01 to TB-03, TB-07, TB-23, TB-24, TB-28; DP-69; P20, P30 Should) |

### M2: GPU and API (stage: core features)
**Goal:** the official `openai` Python SDK streams a chat answer from `ulie serve` on a Kaggle T4.
**Versions:** v0.4 (CUDA backend and kernels), v0.5 (HIP compile, precision rules, Qwen2.5), v0.6 (server, API, metrics, fail-fast, first comparisons).
**Hardware:** Kaggle T4 (free); optional short rental. **Cost:** $0 (PRD 4.2 allows $0-10).
**Needs:** S0 and S1 recorded (M0); S2 passed or its fixes applied.

**Requirement IDs (Must unless marked):** FR-M02, M11, M35, M39, M42, M43, M54, M60, M61, M71, M72 (refusal); FR-M62 (Should);
FR-D04 (GPU), D05, D08, D10; FR-D09 (Should); FR-G04 (CUDA), G05-G07; FR-E03, E04 (FP16), E05;
FR-A01, A02, A04-A10, A12, A15-A22, A25 (Qwen3), A29-A37, A41; AR-15, UC-20 (Qwen2.5 as a registry-only change);
TB-05, TB-06, TB-08, TB-11, TB-15, TB-16, TB-21, TB-22, TB-25, TB-26, TB-29, TB-30; DP-02 (CUDA and ROCm presets); G-04, G-05, G-08, G-10 (M2 parts); UC-06, UC-13, UC-21 (HIP build);
BC-05, BC-07, BC-12-BC-17, BC-21, BC-22, BC-25 (T4); BC-08, BC-11 (Should); AR-07, AR-11, AR-12; UC-02, UC-03, UC-18, UC-23;
NFR-P05-P07, P09, P15, P27, P29; S07, S08, S12-S15, S19-S21; LG08-LG12, LG14, LG21, LG23; M01, M03-M06, M08-M10, M13; R02, R04-R07, R09, R13-R16, R18-R20, R23, R36, R38; SC01, SC07, SC12, SC14, SC16, SC17, SC27, SC30 (compile), SC34;
Should: NFR-P10, P26, LG13, LG15, M15, SC35.

**Exit criteria** (short form of [PRD 17.5](../prd/milestones.md)):
| # | Criterion | Measure |
|---|---|---|
| 1 | Every GPU kernel passes its CPU-twin grid; Qwen3-0.6B and Qwen2.5-1.5B FP16 on T4 pass the correctness suite | 100% grid pass; ≥ 99% greedy match |
| 2 | Same kernel sources compile with HIP in CI; no inline PTX, no literal warp size | ROCm compile-only job green on every push |
| 3 | sm_75+ is Tier 1; CUDA 13 primary, CUDA 12.x if the Kaggle driver needs it | Build matrix green; run on Kaggle |
| 4 | No silent fallback: BF16 model on T4 refused without flag; with flag runs FP16 and says so | Integration test |
| 5 | All v1 routes work; `openai` SDK suite passes, streaming and not | SDK suite green in CI (CPU) and on T4 |
| 6 | Localhost bind by default, API keys, limits, templates from model only, 4xx not crash | One negative test per limit; fuzzers on JSON and templates |
| 7 | One finish line per request; no prompt text logged by default; vLLM-compatible `/metrics`; NVTX ranges in Nsight | Schema tests; `promtool`; Nsight capture |
| 8 | Sticky errors fail fast; NaN fails one request; disconnect frees KV in one step; SSE `error` event | Fault-injection flags; `compute-sanitizer` clean |
| 9 | One model, one device per process; explicit limits; HTTP behind `HttpServer` | Unit and start-up log tests |
| 10 | Benchmark harness trusted (`--fake-model` check); first fair comparison with vLLM and llama.cpp on REF-C and REF-T; decode as % of roofline; cold start; regression baseline | Results committed |
| 11 | Write-up; owner sign-off | Review |

| Epic | Title | Scope |
|---|---|---|
| E2.1 | CUDA backend layer 1 | Device report, driver/version contract, lazy driver load, caching allocator, streams and events as RAII, memory accounting, CUDA 12/13 build matrix (BC-07, BC-08, BC-12, BC-21; NFR-SC27, SC34, M08) |
| E2.2 | GPU kernels and test harness | cuBLAS GEMM; own embedding, RMSNorm, QK-norm, RoPE, SwiGLU, residual; GPU sampler; own simple attention (prefill + decode, GQA); one sync per step; warm-up before ready; kernel CPU-twin grid harness; mmap + pinned staging load (FR-G04-G07, E03-E05, M35; AR-03) |
| E2.3 | HIP portability | `gpu_*` wrapper header from S2, hipBLAS mapping, ROCm compile-only CI job, grep checks (BC-22; AR-07; NFR-SC30 compile) |
| E2.4 | GPU models and precision rules | Qwen2.5 QKV bias, reasoning markers, dtype resolution, BF16-on-T4 refusal and `--allow-fallback`, FP16-safe list, model table entries (FR-M02, M11, M39, M42, M43, M71, M72; BC-13-BC-17; NFR-R13-R16; AR-05) |
| E2.5 | OpenAI-compatible server | `HttpServer` over cpp-httplib, in-process `EngineChannel`, route table, chat/completions/models, SSE byte-compatible, Jinja templates, `<think>` split, logprobs, streaming detokenizer, error envelope, `openai` SDK suite (FR-A01, A02, A04-A10, A12, A15-A22, A25, A29-A33, A41; FR-M54, M60-M62; FR-D05, D08-D10; AR-11) |
| E2.6 | Security at the door | Localhost default, API and admin keys from env/files only, every limit a config key, fuzz targets on request JSON and templates, disconnect → cancel (FR-A34-A37; NFR-S07, S08, S12-S15, S19-S21; AR-12) |
| E2.7 | Logs, metrics and markers | Request ids, one finish line with timestamps, prompt text off by default, Prometheus `/metrics` with vLLM-compatible names, `/health` and `/ready`, NVTX `TS_RANGE` markers (NFR-LG08-LG12, LG14, LG21, LG23; M01, M03-M06, M09, M10, M13) |
| E2.8 | Fail-fast reliability | Sticky device error → exit with clear message, NaN guard per request, OpenAI error envelope, SSE `error` event, fault-injection flags, `compute-sanitizer` job (NFR-R02, R04-R07, R09, R18-R20, R23, R36, R38) |
| E2.9 | Benchmark harness and first comparisons | `bench/run.py` with a lock file, `ulie bench`, pinned `vllm bench serve`, `--fake-model` client check, vLLM and llama.cpp on REF-C and REF-T, single-stream roofline %, cold-start breakdown, regression baseline (NFR-P05-P07, P09, P15, P27, P29; P10, P26 Should) |

### M3: Serving core, the MVP (stage: performance)
**Goal:** 32 concurrent users on an L4 from the CUDA Docker image, with a published report against vLLM and llama.cpp. See [mvp.md](mvp.md).
**Versions:** v0.7 (paged KV pool and scheduler on CPU), v0.8 (paged attention on GPU, BF16 on rented box), v0.9 (prefix cache, admission, lifecycle), v0.10 (Docker, report = **MVP**).
**Hardware:** laptop CPU first; Kaggle T4; rented RTX 3090/4090 (REF-D, ~60-100 h) and L4 (REF-L, ~5-15 h). **Cost:** ~$35-60.
**Needs:** S3 passed.

**Requirement IDs (Must unless marked):** FR-S01-S13, S19; FR-K01-K09, K10 (PagedKV), K19; FR-G08-G10, G21; FR-G11 (Should, if S1 passed); FR-E01, E02, E04 (BF16), E07; FR-M25, M72 (BF16 run);
FR-D15, FR-A26 (Must since 2026-11-26: `n` > 1 with copy-on-write blocks); FR-A03, A24 (Should); FR-A11 (Could);
TB-13, TB-17, TB-19, TB-20 (M3 rows); DP-06, DP-08 to DP-13, DP-15, DP-18, DP-21, DP-23, DP-25 to DP-34, DP-36, DP-37, DP-57, DP-58, DP-60 to DP-62; AR-08, AR-09, AR-10; UC-04, UC-05, UC-07, UC-10, UC-11, UC-14, UC-15 (outside restart);
NFR-P08, P12, P14, P17, P18, P22, P23; S16, S22, S23, S30; M07, M11, M12; R03, R08, R10, R11, R22, R24, R30, R33, R34, R37, R39, R40; SC03, SC08-SC11, SC13, SC18-SC20;
Should: NFR-P11, P13, P16, P24, P28, S31, LG05-LG07, LG24, LG25, M17, M19-M21, R17, R21, R31, SC02, SC21; Could: NFR-LG27, LG28.

**Exit criteria** (short form of [PRD 17.6](../prd/milestones.md)):
| # | Criterion | Measure |
|---|---|---|
| 1 | Block accounting holds every step under fuzzed traces | Invariant never fails; KV waste < 5%; capacity within ±5% of formula |
| 2 | Scheduler trace-replay passes on CPU; identical output under memory pressure; one engine thread; no per-token device alloc | Trace tests; thread-owner assert; allocator call count = 0 during decode |
| 3 | Own paged decode (and FlashInfer if S1 passed) pass one shared grid | 100% grid pass; decode reported as % of bandwidth (NFR-P08, target ≥ 50% at batch 64 is Should) |
| 4 | Prefix cache on/off identical; tenant in hash | Cached TTFT ≤ 20% of uncached |
| 5 | Continuous batching speed-up | ≥ 3x one-at-a-time throughput at 32 users (REF-T, REF-L) |
| 6 | First full report vs vLLM and llama.cpp | 1/10/50/100 users; raw files, defaults and tuned settings; SGLang on shared prefix (Should) |
| 7 | Overload and lifecycle | 503 + `Retry-After` from a bounded queue; deadlines; SIGTERM drain; watchdog limits |
| 8 | Crash and restart on real hardware; soak | OOB kernel on T4 → non-zero exit → Docker restart → serving; 1-hour soak with no growth |
| 9 | Load-test gates on CPU and T4 | 1/10/50/100 streams pass; `/health` fast at full load; metrics < 1% of step time |
| 10 | CPU and CUDA images | Non-root, no weights, probes pass, run on a RunPod pod; image SBOM and OSV scan |
| 11 | TP seams with world size 1 | Unit test with all-ones config |
| 12 | Grafana compose shows TTFT/TPOT/KV use (Should) | Demo run |
| 13 | Write-up and published report; owner sign-off | Review |

| Epic | Title | Scope |
|---|---|---|
| E3.1 | Paged KV pool | Device arena + one KV allocation, fixed-size blocks, append-only block tables, pool sizing from profiled workspace, ref counts, fork and copy-on-write (FR-K19), LRU over free cached blocks, CSR int32 page tables, memory estimator and admission inputs, block size 16/32/64 benchmark (FR-K01-K05, K08, K09, K10; AR-09; NFR-M07, P22, P23, SC08-SC11, SC13) |
| E3.2 | Token-budget scheduler | Grown from S3: continuous batching, one token budget per step, decode-first with long-prefill cap, chunked prefill, recompute preemption, no-evict mode, FCFS, `Policy` interface, k-token step seam, cancellation, narrow KV interface, queue state, fake runner + trace replay, `StepPlan` → `Executor`, persistent batch, sequence groups for `n` > 1 (FR-S01-S13, S19, E01, E02, E07; AR-08; NFR-R03, P13) |
| E3.3 | Paged attention on GPU | Attention op interface, own paged decode (GQA, FP16/BF16 KV), own simple paged prefill over chunks, FlashInfer path if S1 passed, own-vs-library results, BF16 run on rented Ampere/Ada (FR-G08-G11, G21; FR-E04, M72; NFR-P08, P11) |
| E3.4 | Prefix cache | Hash-chain keys with tenant salt and token compare, `PrefixIndex` interface, hit-rate metrics, cache on/off A/B tests, single-tenant docs (FR-K06, K07; NFR-P18, S22, S23) |
| E3.5 | Overload and lifecycle | Bounded admission queue with 503 + `Retry-After`, deadlines, SIGTERM drain, watchdog soft/hard limits, crash-and-restart test on T4, failure-table test map, 1-hour soak (NFR-R08, R10, R11, R22, R24, R30, R33, R34, R37, R39, R40) |
| E3.6 | Docker images and release archives | CPU and CUDA images (non-root, no weights, probes, image contract tests), self-contained tar/zip without admin, image SBOM + OSV scan, TLS-by-proxy example, release workflow from a tag, image smoke tests and install page, RunPod run (NFR-S16, S27, S28, S30, P27; DP-06, DP-08 to DP-13, DP-15, DP-18, DP-21, DP-23, DP-25 to DP-34, DP-36, DP-37, DP-57, DP-58, DP-60 to DP-62; [D19](../decisions.md)) |
| E3.7 | Parallel seams | `ParallelConfig`, `NullCommunicator`, sharding rules, local head counts, world-size-1 tests (FR-M25; AR-10; NFR-SC03) |
| E3.8 | MVP benchmark report and dashboards | Load-test gates on CPU and T4, capacity at the default SLO, report vs vLLM and llama.cpp at 1/10/50/100 users, SGLang shared-prefix run (Should), Prometheus + Grafana compose (Should) (NFR-P12, P14, P15, P17, SC18-SC20, M11, M12; P16, P24, M17, M19-M21 Should) |
| E3.9 | API extras on the serving core | `n` > 1 sharing prompt blocks and prompt arrays (FR-D15, A26 Must), chat `logprobs`, Node SDK smoke tests, `/tokenize` (FR-A03, A24 Should; FR-A11 Could) |

### M4: Models and optimisation (stage: performance, continued)
**Goal:** the same Q4_K_M GGUF file served by ULIE and llama.cpp side by side; KV capacity before and after int8 KV.
**Versions:** v0.11 (more model families, decoding extras), v0.12 (quantized KV, graphs, fusions), v0.13 (GGUF), v0.14 (sliding window, MoE, INT4, own prefill, CPU breadth).
**Hardware:** Kaggle T4; rented RTX 4090/L4 at the milestone (~20-30 h). **Cost:** ~$10-20.

**Requirement IDs:** Must: FR-M03, M05 (other RoPE types), M16 (Mistral), M74, M75 (per shipped type), FR-K11, FR-G14 (int8), FR-A25 (R1-Distill), BC-24, BC-14 (row 5), UC-20, AR-15 (re-check), TB-18 (PPL/KL); NFR-SC20, P29 (re-run).
Should: FR-M04, M07, M08, M36, M37, M55, M73, M80-M83; FR-M84 (Must once GGUF ships); FR-K10 (SlidingKV), K12, **K20 (radix-tree prefix index)**; **FR-S20 (beam search), S21 (overlap scheduling)**; FR-G03, G12, G13, G14 (FP8), G15, G16, G18, G19; FR-E06; FR-D11, D12; FR-A23; BC-20; UC-16; NFR-P19, P25, P28 (re-measure), S05, LG19, SC04, SC15, SC31. Could: FR-D14, NFR-M16.

**Exit criteria** (short form of [PRD 17.7](../prd/milestones.md)):
| # | Criterion | Measure |
|---|---|---|
| 1 | Llama 3.x, Mistral, SmolLM3 (and other listed Llama-layout families) pass | Tiny-random CI test + real-model logits test each; Apache/MIT models only in CI |
| 2 | GGUF v3 reader, 7 types, CPU then CUDA (Should) | Q4_K_M greedy = llama.cpp; logits within tolerance; KL vs FP16 reported; fuzzed |
| 3 | Sliding window and MoE (Should) | OLMoE or Qwen3-MoE matches HF; MoE speed reported |
| 4 | int8 KV (T4), FP8 KV (L4, Should) | ≥ 1.9x token capacity; KL vs 16-bit reported |
| 5 | CUDA graphs and fusions (Should) | Step time with and without, misses included |
| 6 | INT4 GPTQ/AWQ (Should) | Quality and speed vs FP16 reported |
| 7 | Own FlashAttention-style prefill (Should, learning) | Passes shared grid; benchmarked; option, not default |
| 8 | CPU TP=2 = TP=1; AVX-512 variant picked when present (Should) | CPU test; start-up log |
| 9 | Radix-tree prefix index and overlap scheduling pass the interface and equality tests and are measured; beam search matches HF beams (Should) | A/B tests; hit rate, TTFT and step time committed |
| 10 | Load-test gates and regression budget re-run | Pass vs M3 |
| 11 | Write-up; owner sign-off | Review |

| Epic | Title | Scope |
|---|---|---|
| E4.1 | More Llama-layout families | Llama 3.x (`llama3` RoPE), Mistral, SmolLM3 (NoPE layers, partial rotary), `linear`/`yarn` RoPE, R1-Distill reasoning, registry-only additions with a path check, logits tests (FR-M03-M05, M16; FR-A25; AR-15, UC-20) |
| E4.2 | Quantized KV | int8 KV with per-token-head scales fused into KV write and attention, FP8 E4M3 KV on sm89+, capability gating, capacity and quality report (FR-K11, K12, G14; BC-24; NFR-P25, SC15) |
| E4.3 | CUDA graphs and fusions | Decode graphs per batch-size bucket, residual+RMSNorm and RoPE+KV-write fusions, each measured (FR-E06, G15; NFR-P19) |
| E4.4 | GGUF | GGUF v3 reader (strict, fuzzed), 7 tensor types, Q/K permutation handling, tokenizer from HF repo, CPU dequant + GEMV, GPU dequant at load, ggml as oracle (FR-M36, M37, M55, M80-M84, G16; NFR-S05) |
| E4.5 | Sliding window and MoE | Per-layer `layer_types` window in own kernels, SlidingKV cache kind, softmax top-k router, naive gather/scatter expert op (FR-M07, M08, G13, G19; FR-K10 SlidingKV) |
| E4.6 | INT4 weight-only | Quant method as plug-in unit, GPTQ/AWQ loader, Marlin-style kernel, quality gate per type (FR-M73-M75, G18) |
| E4.7 | Own FlashAttention-style prefill | Tiled online-softmax causal prefill as a learning option, shared grid, prefill MFU vs library path (FR-G12; NFR-P11) |
| E4.8 | CPU breadth | AVX-512 variant chosen at start-up, ARM NEON memory-bound kernels, CPU TP=2 with thread communicator (FR-G03, BC-20; NFR-SC04, SC31) |
| E4.9 | Decoding and API extras | Prompt logprobs and `echo`, per-request token-mask hook, `logit_bias` (FR-D11, D12, A23 Should; FR-D14 Could) |
| E4.10 | Mini-SGLang items (added 2026-11-26) | Overlap (zero-overhead) scheduling after a host-time profile; RadixAttention radix-tree `PrefixIndex` with partial-block reuse through copy-on-write; beam search on shared blocks (FR-S21, K20, S20; NFR-P28; [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md) and [ADR-0017](../adr/0017-token-budget-step-scheduler.md) amendments) |

### M5: Production and breadth, v1.0 (stage: production)
**Goal:** v1.0 release: tar/zip and Docker images, published results on NVIDIA and AMD, dated compatibility matrix.
**Versions:** v0.15 (worker mode, Windows), v0.16 (AMD MI300X, ROCm image), v0.17 (headline runs), v1.0 (release hardening, traceability review).
**Hardware:** rented MI300X (~15-20 h at $2.39/h), RTX 4090/L4 (~10-20 h), H100 (~5 h); free CI runners. **Cost:** ~$50-85.

**Requirement IDs:** Must: BC-23, AR-14 (backend add-only), BC-25 (all rows), NFR-SC30 (run), NFR-P07 (target), NFR-P14 (published), plus every remaining Must.
Should: UC-15 (worker), UC-21 (AMD run); DP-38 to DP-43 (Kubernetes on kind); NFR-P21, S29, LG22, M18, R25-R29, R32, R41, SC24, SC25, SC29. Could: FR-M09, M10; NFR-S06, S17; NFR-P16 (TensorRT-LLM part).

**Exit criteria** (short form of [PRD 17.8](../prd/milestones.md)):
| # | Criterion | Measure |
|---|---|---|
| 1 | Full suite passes on MI300X (gfx942); AMD numbers published (Should); HIP sticky-error behaviour recorded; ROCm image built | Suite run on RunPod; results committed |
| 2 | Worker mode (Should) | `kill -9` worker → front up, 503, worker restarts; no orphan holds VRAM; IPC cost per token published |
| 3 | Headline targets met or missed with the reason | Single-stream decode ≥ 70% of roofline on REF-T and REF-L; throughput vs vLLM at 64 users; TensorRT-LLM ceiling on L4 (Could) |
| 4 | Release artefacts | tar/zip without admin; CPU, CUDA, ROCm images; SemVer and changelog; attestations if public |
| 5 | Windows | CPU tested in CI; CUDA built, not GPU-tested; Ctrl-C shutdown (Should) |
| 6 | Compatibility matrix published and dated | Every cell tested / untested / out of scope |
| 7 | Replicas share no state; two replicas behind nginx survive one stopping (Should) | Compose test |
| 8 | Release gates | Sanitizers, soak, load gates, regression budget, no open high/critical vulnerability, toolchain facts re-checked |
| 9 | Every Must in PRD and nfr.md passes its verification; every slipped Should has a reason | Traceability review |
| 10 | v1.0 write-up; owner sign-off; tag | Review |

| Epic | Title | Scope |
|---|---|---|
| E5.1 | Worker-process mode | Front-end + engine-worker processes over an IPC `EngineChannel`, supervisor, crash-loop breaker, orphan-VRAM check, IPC cost per token, Windows Ctrl-C (NFR-R25-R29, R32) |
| E5.2 | Windows and platform breadth | Windows + CUDA build in CI, Windows worker mode, model compatibility table, dated support matrix (NFR-SC29; BC-25; FR-M42) |
| E5.3 | AMD MI300X validation | Full suite on gfx942 via HIP, backend add-only rule check, ROCTx markers, HIP sticky-error behaviour, ROCm image, AMD numbers on REF-A (BC-23, AR-14; NFR-SC30, P21, R41, M15, M18) |
| E5.4 | Headline performance runs | Single-stream roofline % on REF-T and REF-L, throughput vs vLLM at 64 users, H100 final runs, TensorRT-LLM ceiling on L4 (Could) (NFR-P07, P14, P16) |
| E5.5 | Release hardening and packaging | SemVer, changelog, deprecation warnings, SBOM per release, attestations, regression budget vs previous release, built-in TLS (Could), toolchain re-check (NFR-LG22, S29, P29, SC35; S06, S17 Could) |
| E5.6 | Replicas and deploy examples | Stateless replicas behind nginx, per-replica prefix-cache docs, Kubernetes example manifests tested on kind (NFR-SC24, SC25; DP-38 to DP-43, DP-62 Should) |
| E5.7 | Could items if time allows | MoE router extras, grouped-GEMM MoE (FR-M09, M10) |
| E5.8 | v1.0 traceability review | Each Must row mapped to a passing test or report; slipped Shoulds with reasons; v1.0 write-up and tag |

### After v1.0: breadth and polish (v1.x)
Pick by interest. Each item gets its own done-check and, if it changes the design, an ADR first
([PRD 4.9](../prd/scope-and-phases.md)). Order follows [feasibility §2](../research/feasibility.md).

| Epic | Title | Scope |
|---|---|---|
| E6.1 | Hybrid linear attention | Qwen3.5 Gated DeltaNet text path using the reserved `State` cache kind; then Mamba-2 hybrids (FR-M13, M14) |
| E6.2 | Tensor parallelism | TP=2 over NCCL on Kaggle 2x T4, then TP=4 rented; optional 70B demo (FR-E09; NFR-SC05) |
| E6.3 | Speculative decoding | n-gram drafts, then EAGLE, on the k-token step seam (FR-D16) |
| E6.4 | Structured outputs and tools | XGrammar `GrammarBackend`, `response_format`, Qwen-style tool calling (FR-D13, A27, A28, M63) |
| E6.5 | More quantization | FP8 W8A8, SmoothQuant, FP4, GGUF i-quants, 2-bit KV (FR-M76, M77, K15) |
| E6.6 | Memory tiers and scheduler upgrades | CPU KV offload, block export/import, priorities with aging, fair scheduling (FR-K13, K14, S14, S15). The radix-tree index and overlap scheduling moved to M4 (E4.10) on 2026-11-26 |
| E6.7 | API and platform extras | Responses API subset, OpenTelemetry build flag, loadable backends, Python bindings (FR-A13; BC-26; [D21](../decisions.md)) |
| E6.8 | Learning kernels and AMD fast paths | Own GEMM vs cuBLAS, CK/aiter attention on AMD (FR-G22, G23) |

## 6. Order and dependencies
```
M0 research (done) -> S0/S1 + baselines + owner review -> M1 (CPU)
                                     S2 --------------> M2 kernels (E2.2, E2.3)
     S3 (passed 2026-11-27, HF Python model) --------> M3 core (E3.1, E3.2)
M1 -> M2 -> M3 (MVP, v0.10) -> M4 -> M5 (v1.0) -> v1.x
```
- Inside M2, E2.5-E2.8 (server) can run on CPU while waiting for Kaggle quota.
- Inside M3, E3.1 and E3.2 are built and tested on CPU before any rental. Rent only for E3.3 (BF16, FlashInfer) and E3.8 (report).
- M4 epics are independent of each other; if effort runs over, they slip in the order of [PRD 4.8](../prd/scope-and-phases.md): E4.7, E4.6, E4.5, E4.4, then E4.10 last (owner-approved mini-SGLang items). E4.10's beam search needs M3's copy-on-write (ULIE-322a).

## 7. Open points for owner review
| # | Point | Proposal |
|---|---|---|
| 1 | Effort and cost per milestone differ slightly between [PRD 4.2](../prd/scope-and-phases.md) and [PRD 17.11](../prd/milestones.md) | Resolved: PRD 4.2 now links to 17.11 and has no effort figures |
| 2 | int8 KV is Should in PRD 17.7 but FR-K11 / FR-G14 (int8) are Must at M4 | Resolved: PRD 17.7 #4 now says Must, and 17.10 lists int8 KV as may-not-slip |
| 3 | S2 and S3 are new spikes not named in PRD 17.2 | Gate only the epics named in section 4; add them to PRD 17.2 if accepted |
| 4 | Version numbers (v0.1-v0.17, v1.0) are plan labels | Resolved: [roadmap.md](roadmap.md) is now a pointer to this plan |
| 5 | The ticket backlog is about 64 weeks against 30-50 | See [backlog.md](backlog.md) open points O-1 to O-11 |
| 6 | Parallel sampling with copy-on-write (Must, M3), RadixAttention, overlap scheduling and beam search (Should, M4) were added on 2026-11-26 so ULIE covers a mini vLLM and a mini SGLang | Done: PRD FR-K19, K20, S19-S21; ADR-0016 and ADR-0017 amendments; recorded as D22 |
