> **Superseded on 2026-11-30 by [docs/plan/tasks.md](../plan/tasks.md) (decisions D25, D26).** Kept as history; do not update. Each task in tasks.md names the ULIE-xxx tickets it replaces. Tickets not named there move to [plan/roadmap.md](../plan/roadmap.md) or are dropped.

# Backlog: tickets for M1 to M5

**Status:** v1.0 draft, 2026-11-26, pending owner review · **Built from:** the five checked
milestone backlogs (M1-M5), [milestones.md](milestones.md), [mvp.md](mvp.md),
[PRD 17. Milestones](../prd/milestones.md), [PRD section 8](../prd/functional-requirements.md),
[nfr.md](../nfr.md), the 2026-11-26 amendments to [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md)
and [ADR-0017](../adr/0017-token-budget-step-scheduler.md), and the
[landscape notes](../research/landscape/) · **Companions:** [milestones.md](milestones.md) (epics and exit
checks), [mvp.md](mvp.md) (what M3 delivers)

This file turns the milestone plan into **tickets**. A ticket is the smallest piece of work that
ends in one reviewed commit. It owns no requirement IDs: every ID in a ticket points to a row in
the PRD or [nfr.md](../nfr.md). If a ticket and the PRD disagree, the PRD wins and the ticket is fixed.

## 1. How to work a ticket
**One ticket per Claude Code session.** Start a fresh session, name the ticket, and finish it in
that session. A ticket is at most 2 days of work, so it fits.

| Step | What happens | Who |
|---|---|---|
| 1. Concept and quiz first | Claude explains the "Learn first" concept in plain English, using the linked landscape note, then asks the 1-3 quiz questions. Code starts only after the owner has answered | Claude writes, owner answers |
| 2. Tests first | Claude writes the tests that the "Done when" line names (golden outputs, CPU-twin grids, negative cases). They fail at first | Claude writes, owner reviews |
| 3. Build | The smallest code that makes the tests pass. Modern C++ is explained as it comes up | Claude writes, owner reviews |
| 4. Check "Done when" | Run the exact command or check in the ticket. Numbers go under `results/` by the [benchmark protocol](benchmarking.md) | Claude runs, owner checks |
| 5. Owner review | The owner reads the diff and the test output, and approves or sends it back | Owner |
| 6. One commit | One commit per ticket. The message names the ticket (`ULIE-123: ...`) and has a short body: what, why, what did not work | Owner says when |

The version-level steps in [milestones.md §2](milestones.md) (measure, write up) happen in the
last ticket of each version or milestone (for example ULIE-313, ULIE-336d, ULIE-435b).

## 2. Conventions
| Item | Rule |
|---|---|
| Ticket ID | `ULIE-<milestone><nn>`, for example ULIE-123 is M1. A letter suffix (303b) marks a split ticket, so old numbers keep their meaning. ULIE-436 to 438 come after 435 in number but run before the M4 close tickets |
| Fields | Epic · Size · Depends on · Requirements, then Goal, Steps, **Done when**, **Learn first** |
| Size | S = half a day, M = 1 day, L = 2 days. No ticket is above 2 days. M2 tickets were sized on a coarser scale (S up to 1 day, M up to 2 days); the summary uses the realistic M2 total from its review |
| Depends on | Ticket numbers (with or without `ULIE-`), "M3 closed", or a spike result (S1, S3). Inside a milestone the graph has no cycles |
| Requirements | IDs from the PRD and nfr.md. "(GPU)", "(T4)", "(Should)" name the part of a row the ticket covers. A Must row may need several tickets (section 9) |
| Done when | A command, a CI job, or a committed results folder. Never "looks right" |
| Learn first | Paths are under `docs/research/landscape/` unless they start with `domains/` (under `docs/research/`) or `adr/` (under `docs/`). "§n" is a section number in that note |
| Hardware | Laptop CPU and free CI runners first, then the free Kaggle T4, then a planned rental. A ticket that needs a rental says so |
| Tool names | Used the same way in every milestone: `tools/check_results.py` (results folders, from ULIE-133a), `tools/check_traceability.py` (Must rows → tests, from ULIE-139, extended in ULIE-534a), `ulie bench` (the CLI subcommand; "ulie-bench" in nfr.md means the same), `tools/loadtest_gates.py` and `tools/soak.py` (from M3) |
| Priority | Tickets carry no priority. A ticket whose requirements are all Should or Could says so in its title; it may slip with a written reason ([PRD 4.8](../prd/scope-and-phases.md)) |

## 3. Summary
Days use S = 0.5, M = 1, L = 2 (M2: the realistic estimate from the M2 review). Weeks = days ÷ 5. The plan
estimates are from [milestones.md §3](milestones.md).

| Milestone | Tickets | Sizes | Days | Weeks | Plan estimate (weeks) |
|---|---|---|---|---|---|
| M1 Foundations on CPU | 56 | 7 L, 39 M, 10 S | 58 (53.5 without optional 134c, 135a/b) | 11.6 | 4-6 |
| M2 GPU and API | 58 | 51 M, 7 S | 75 (upper bound 109) | 15.0 | 6-9 |
| M3 Serving core (MVP) | 65 | 10 L, 49 M, 6 S | 72 | 14.4 | 8-14 |
| M4 Models and optimisation | 66 | 7 L, 49 M, 10 S | 68 (Must path ~16) | 13.6 | 6-10 |
| M5 Production (v1.0) | 43 | 6 L, 36 M, 1 S | 48.5 (41.5 without Could) | 9.7 | 6-11 |
| **Total** | **288** | | **321.5** | **64** | **30-50** |

**Reading the numbers.** The backlog is about 321.5 days (64 weeks), against the plan's 30-50 weeks.
Most of the gap comes from Must rows the plan's ID lists left out (DP, TB, BC rows), from splitting
tickets that were over 2 days, and from honest sizing. M4 and M5 hold most of the Should and Could
days that can slip. The owner decides how to close the gap (open point O-1).

**Added on 2026-11-26 (owner-approved, mini vLLM + mini SGLang):**
| Feature | Requirement | Tickets | Milestone | Days |
|---|---|---|---|---|
| Parallel sampling (`n` > 1) with shared KV blocks and copy-on-write | FR-K19, FR-S19 (new, Must); FR-D15, FR-A26 (raised to Must) | 322a, 322b, 322c, 322d | M3 | 3.5 (replaces the old 2-day ULIE-322) |
| Beam search on shared blocks | FR-S20 (new, Should) | 438a, 438b | M4 | 3 |
| RadixAttention (radix-tree `PrefixIndex`) | FR-K20 (new, Should; replaces FR-K16) | 437a, 437b, 437c | M4 | 3.5 |
| Overlap (zero-overhead) scheduling | FR-S21 (new, Should; replaces FR-S16) | 436a, 436b, 436c | M4 | 3.5 |

Also added at merge to close coverage gaps (M3 image and release rows DP-06 to DP-62): 331d, 332d,
332e, 332f.

## 3.1 Open points for the owner
| # | Point | Proposal |
|---|---|---|
| O-1 | The backlog (about 321.5 days) is well above the plan's 30-50 weeks | Pick one: raise the estimates in [milestones.md §3](milestones.md) and PRD 17.11; or move the first milestone of some Must rows (O-2); or drop Should work early. Until then the plan shows both numbers |
| O-2 | M1 is about 11 weeks against 4-6 | Candidates to move from M1 to M2 in the PRD: TB-07 (traceability script), DP-04 (offline build), DP-64/DP-67 (`reuse lint`), BC-25, the SmolLM2 part of TB-10 |
| O-3 | FR-A38 (Must, M1) names `messages` input, and TB-12 (M1) tests chat templates, but chat templates (FR-M60) are M2 | Move the `messages` part of FR-A38 and the template part of TB-12 to M2 (ULIE-235) |
| O-4 | TB-14 (M1) tests penalties, but FR-D09 is Should at M2. TB-10 wants SmolLM2 (Llama layout) in M1 CI, while FR-M03 (Llama) is M4 | ULIE-124 stubs penalties; ULIE-121b maps `LlamaForCausalLM` early. Or move those parts to M2/M4 |
| O-5 | int8 KV is Should in PRD 17.7 but Must in FR-K11 / FR-G14 | Resolved: PRD 17.7 #4 now says Must (408-412) |
| O-6 | BC-14 row 5 (FP8 KV refused, no flag ever falls back) contradicts the general BC-14 text (rows 1-6 run with a flag) | Fix the BC-14 text; ULIE-408 follows row 5 |
| O-7 | DP-10 (Must, M3) wants an AVX-512 variant in the CPU archive, but FR-G03 (AVX-512) is Should at M4 | ULIE-332d ships the variant layout with AVX2 only; ULIE-432a adds AVX-512. Change DP-10 to "M3 (M4)" |
| O-8 | nfr.md says `ulie-bench`; the PRD says `ulie bench` | Backlog uses `ulie bench`; align nfr.md at its next edit |
| O-9 | ULIE-501 creates the next free decision number (IPC transport; D22 is taken) | Owner review, like D8-D21 |
| O-10 | [architecture.md](architecture.md) still says "overlap scheduling: defer" and "radix tree later, if measured" | Resolved 2026-11-27: architecture.md updated (D22) |
| O-11 | Assumptions not yet checked: Modal free credit covers a weekly T4 job (207); the pinned vLLM still runs on sm_75 (256) | Check at M2 start; fallbacks are written in the tickets |

## 4. M1: Foundations on CPU (v0.1-v0.3)
**Goal:** `ulie generate` on the laptop gives the same greedy text as Hugging Face for Qwen3-0.6B.
**Versions:** v0.1 = build, CI, supply chain, core types, safetensors, registry (101-118c, 137-142); v0.2 = tokenizer (119a-120); v0.3 = forward pass, decoding, CLI, measurement, close (121a-136).
**Hardware:** laptop CPU and free GitHub runners (Linux x86-64 and arm64, Windows x64, macOS arm64). **Cost:** $0.
**Gate:** phase 0b closed (S0, S1 and baselines recorded, owner review of the PRD).
**Size:** 56 tickets: 53.5 days, plus 4.5 days of optional Should/Could work (134c, 135a, 135b).
**Notes:**
- Spike S3 ran on 2026-11-27 with the HF Python model and passed, so it has no ticket here.
- PRD 17.4 #12 (architecture rules) is covered by AR-01/02 (104), AR-03 (111a/b), AR-04 (110), AR-05 (127), AR-06 (114a, 115), AR-12 (105, 114a/b), AR-13 (101), AR-14 and AR-21 (109), AR-22 (138, 136), AR-23 (112, 119a).
- ULIE-113 (AVX2) stays in M1: BC-18 and FR-G02 are Must at M1.

### ULIE-101: Repo skeleton, CMake presets and pinned dependencies
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.1 | M | none | NFR-S25, NFR-SC33, AR-13, DP-02, DP-16 |

**Goal:** an empty `ulie` binary builds from a pinned CMake skeleton with the `src/` layout from architecture.md.
**Steps:**
- Create `src/{core,obs,app,api,server,engine,cache,models,weights,tokenizer,ops,kernels,backends}`, `tests/`, `tools/`.
- Add `CMakePresets.json` with names that state the backend and build type: `cpu-release`, `cpu-debug`, `cpu-asan` (DP-02). CUDA and ROCm presets come at M2.
- FetchContent GoogleTest, CLI11, nlohmann/json and yaml-cpp, each with `URL_HASH SHA256=`.
- Add `toolchain.lock` with compiler, CMake and Rust versions.
- `ulie --version` prints version, git commit, build type, compiled-in backends and the pinned toolchain (DP-16).
- Add a CMake check that fails on any `FetchContent_Declare` without `URL_HASH`. Add a planted unhashed entry as a negative test.
- Add a CMake target-link check that enforces AR-13 layering (a lower layer may not link a higher one).

**Done when:** `cmake --preset cpu-release && cmake --build --preset cpu-release && ctest --preset cpu-release` passes. `./build/cpu-release/ulie --version` prints all DP-16 fields plus the toolchain. `ctest -R cmake_pin_check_negative` shows that the planted unhashed entry fails configure.
**Learn first:** CMake targets vs variables, FetchContent, and why hash pinning stops supply-chain attacks. Quiz: (1) What does `URL_HASH` protect against that a git tag does not? (2) Why is a "preset" better than a README of flags? Note: none in landscape. Read domains/security-and-supply-chain.md F9 and adr/0018.

### ULIE-102: CI on four CPU platforms, Actions pinned by SHA
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.1 | M | 101 | NFR-SC26, NFR-SC28, NFR-S26, TB-04 |

**Goal:** every push builds and tests on Linux x86-64 (Tier 1) and on Linux arm64, Windows x64 (MSVC) and macOS arm64 (Tier 2).
**Steps:**
- Add `.github/workflows/ci.yml` with a 4-runner matrix.
- Pin every `uses:` to a full 40-character commit SHA, with the tag in a comment.
- Add `dependabot.yml` for GitHub Actions.
- Add `tools/check_actions_pinned.sh`. It fails on any `uses:` line without a SHA (local `./` actions are allowed).
- Note: the ROCm compile-only job in TB-04 starts at M2, with the first shared kernel.

**Done when:** 4/4 matrix jobs are green on a push. `tools/check_actions_pinned.sh` exits 0. This command prints nothing: `grep -hE '^\s*-?\s*uses:' .github/workflows/*.yml | grep -vE '@[0-9a-f]{40}|uses: \./'`. A planted `@v4` fixture makes the script exit non-zero.
**Learn first:** Tier 1 vs Tier 2 support, and the Trivy/tj-actions tag-hijack attacks. Quiz: Why does pinning to `@v4` not protect you? Note: none in landscape. Read adr/0008 and domains/deployment-and-environments.md.

### ULIE-103a: Dependency list, SBOM and third-party notices
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.1 | M | 102 | NFR-S28 |

**Goal:** CI writes an SPDX 2.3 SBOM plus a CycloneDX copy, and `THIRD_PARTY_NOTICES`, all from one hand-kept dependency list.
**Steps:**
- Add `deps/dependencies.yaml` (name, version, URL, hash, licence). The build reads its hashes, so the list and the build cannot drift.
- Generate `sbom.spdx.json` and `sbom.cdx.json` from the list. ULIE-119b adds the `cargo-cyclonedx` output.
- Generate `THIRD_PARTY_NOTICES` from the same data.

**Done when:** the CI artifact holds `sbom.spdx.json` and `sbom.cdx.json`, and both pass schema validation (`tools/validate_sbom.sh`). A test shows that a dependency missing from the list fails the build.
**Learn first:** what an SBOM is for, and SPDX vs CycloneDX. Quiz: Which file tells you whether a CVE affects your release? Note: none in landscape. Read adr/0022 and domains/security-and-supply-chain.md F9.

### ULIE-103b: OSV-Scanner on every PR and weekly
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.1 | S | 103a | NFR-S27 |

**Goal:** known vulnerabilities in source dependencies block the merge unless a written waiver exists.
**Steps:**
- Run OSV-Scanner on the SBOM and lockfiles on every PR and on a weekly schedule.
- Fail on high or critical, unless `security/waivers.yaml` has an entry with a reason and an expiry date.
- Add a self-test fixture SBOM that names a known-vulnerable version.

**Done when:** the `osv` CI job is green on main. The self-test step runs OSV-Scanner on `tests/fixtures/osv-vulnerable/` and expects a non-zero exit, and it passes.
**Learn first:** CVE, severity and waivers. Quiz: Why must a waiver have an expiry date? Note: none in landscape. Read domains/security-and-supply-chain.md F9.

### ULIE-104: Sanitizer job and architecture guard checks
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.1 | M | 102 | NFR-R35, NFR-M14, AR-01, AR-02, BC-03 |

**Goal:** CI runs the tests under ASan, LSan and UBSan, and grep checks enforce the layering rules.
**Steps:**
- Add a `cpu-asan` CI job (`-fsanitize=address,undefined`, leak detection on, `halt_on_error=1`).
- Add `tools/check_arch.sh --root <dir>`. It fails on CUDA, HIP, NVTX, ROCTx, NVML or ITT includes outside `src/backends/` and `src/kernels/`.
- In the same script, fail on any Python file or embedded interpreter under `src/`.
- Also fail on comparisons against device product-name strings outside the detection code.
- Add one fixture tree per rule under `tests/arch_fixtures/`, each with one planted violation.

**Done when:** the `sanitizers` CI job is green with zero reports. `tools/check_arch.sh --root .` exits 0. `ctest -R arch_check_` runs the script on each fixture tree and expects a non-zero exit naming the rule.
**Learn first:** what ASan, LSan and UBSan each catch. Quiz: Which sanitizer finds a signed integer overflow? Which finds a use-after-free? Note: none in landscape. Read domains/reliability.md.

### ULIE-105: Core types: dtypes, tensor view, errors
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.2 | M | 101 | FR-G02, FR-M70, AR-12 |

**Goal:** shared `core` types that every layer uses: `DType` (F32, F16, BF16, integer types), a non-owning `TensorView` (shape, strides, dtype), and a typed `Status`/`Result` error.
**Steps:**
- Write `DType` with size and name helpers.
- Write F16↔F32 and BF16↔F32 conversion, round-to-nearest-even.
- Write `TensorView` with checked shape arithmetic (no overflow).
- Write `Result<T>` and error codes. No `assert` on input-derived values.
- Teach RAII, move semantics and `std::span` while writing these.

**Done when:** `ctest -R core_` passes. The tests cover exhaustive F16 round-trips (all 65,536 bit patterns), BF16 rounding edge cases (NaN, Inf, subnormal) and shape overflow rejection.
**Learn first:** floating-point formats FP32, FP16 and BF16 (range vs precision). Quiz: Why does BF16 overflow less than FP16? What is round-to-nearest-even? Note: techniques/quantization.md §3.1 and §3.7.

### ULIE-106: JSON Lines logger
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.7 | M | 101 | NFR-LG01, NFR-LG02, NFR-LG03 |

**Goal:** `obs::Log` writes one JSON object per line to stderr, with the required fields and five levels.
**Steps:**
- Fields: `ts` (RFC 3339 UTC, ms), `level`, `event` (stable snake_case), `msg`, `component`, plus extra key-values.
- Levels: error, warn, info, debug, trace. Default info. Settable in code. ULIE-126a wires `log.level`.
- Keep stdout free for CLI output.
- The `startup` line is in ULIE-140, because it needs CPU detection.

**Done when:** `ctest -R log_` passes. A test parses every stderr line of a test run as JSON and checks the required fields. Level filtering is tested.
**Learn first:** structured logs vs printf logs, and why event names must be stable. Quiz: Why stderr for logs and stdout for output? Note: none in landscape. Read domains/observability.md.

### ULIE-107: Metrics registry interface
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.2 | M | 101 | NFR-M02 |

**Goal:** our own `Metrics` interface with atomic counters, gauges, fixed-bucket histograms and a Prometheus text writer.
**Steps:**
- Write the interface and an in-process registry with label support.
- Use `std::atomic` for counters and gauges, and fixed buckets for histograms.
- Add a text exposition writer (no HTTP yet; that is M2).
- Add a small multi-threaded increment stress test.

**Done when:** `ctest -R metrics_` passes. The writer output matches a golden text file. 8 threads × 1M increments give an exact count.
**Learn first:** counter vs gauge vs histogram, and atomics and memory order (relaxed is enough here). Quiz: Why can't a histogram's percentiles be added across servers? Note: none in landscape. Read adr/0019.

### ULIE-108: Hugging Face reference fixture tools
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.4 | M | 101 | FR-M40, FR-M41, FR-M44, AR-02, TB-09 |

**Goal:** Python scripts in `tools/` (never used at run time) produce the reference fixtures that the C++ tests compare against.
**Steps:**
- Write `tools/make_reference.py` (the name TB-09 uses) with a pinned `requirements.txt`.
- It writes per-tensor shape and checksum dumps, last-token logits, greedy tokens, top-k logprobs and golden token ids.
- Every fixture records the `transformers` version and the model `repo@commit`.
- Models: Qwen3-0.6B at a pinned `repo@commit`, plus a tiny random Qwen3-layout checkpoint made with a fixed seed.
- Keep the allow-listed models (Apache-2.0 or MIT) in one config file, `tools/models_allowlist.yaml`.
- Commit small fixtures. Fixtures for big models are regenerated, not committed. A fixture change is a reviewed PR.

**Done when:** `python tools/make_reference.py --model tiny --out tests/fixtures/tiny` run twice gives byte-identical output (`diff -r` is empty). `tools/check_arch.sh` still shows no Python under `src/`.
**Learn first:** golden tests and tolerances (FP32 ~1e-4). Quiz: Why compare logits and not only greedy text? Note: none in landscape fits. Read domains/testing-and-benchmarking.md and adr/0021.

### ULIE-109: Device layer 1 and CPU device
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.2 | M | 105, 104 | BC-01, BC-02, BC-03, AR-14, AR-21 |

**Goal:** layer 1 of the backend contract (`Device`, `Buffer`, `Stream`, `Event`, `DeviceCaps`, `api_version`) is implemented for the CPU.
**Steps:**
- Write the interfaces. Buffer kinds: weights, KV, scratch, host-pinned. Add async copy, `memory_stats()` and `last_error()`.
- All resources are RAII types under `src/backends/`.
- `DeviceCaps` holds the ISA flags (AVX2, AVX-512, NEON). ULIE-140 fills them from real detection.
- Write the CPU device. Its stream runs synchronously, and async copy completes at once.
- Registration refuses a backend with the wrong `api_version` (BC-02, Should).

**Done when:** `ctest -R device_` passes. Memory stats track alloc and free exactly. A fake backend with the wrong version is refused. The `cpu-asan` job shows no leaks for `device_` tests.
**Learn first:** RAII and the rule of zero/five, and why an interface sits in front of hardware. Quiz: What goes wrong if a `Buffer` is copyable? Note: engines/llama-cpp.md §3 (ggml backend split).

### ULIE-110: Ops registry fixed at load
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.2 | M | 109 | FR-G01, BC-04, AR-04 |

**Goal:** an ops registry keyed by op × dtype × device kind, ranked, with `supports(caps, desc)`, resolved once at model load.
**Steps:**
- Registry entry: op, dtype, device kind, rank, `supports()`, launch function.
- Write `resolve(model_ops, caps)`. It returns an op table or a load error naming the op, dtype and device.
- Log each chosen implementation at info.
- No per-token lookups: the forward pass calls through the resolved table.

**Done when:** `ctest -R registry_` passes. The tests show that rank order wins, that `supports()==false` skips an entry, and that a fake device hiding an op fails the load with op, dtype and device named.
**Learn first:** dispatch at load vs dispatch per call. Quiz: What is the cost of choosing a kernel every token? Note: engines/llama-cpp.md §4.

### ULIE-111a: CPU reference kernels: elementwise and norms
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.2 | M | 110, 108 | FR-G02, AR-03 |

**Goal:** portable C++ FP32 reference kernels for embedding lookup, RMSNorm (also used as QK-norm), residual add, SwiGLU and softmax, registered in the ops registry.
**Steps:**
- Add `tools/make_kernel_fixtures.py` (NumPy) for a shape grid.
- Write each kernel and register it as the CPU reference.
- Use FP32 accumulation in reductions.

**Done when:** `ctest -R kernel_ref_elem_` passes on all 4 CI runners, within 1e-5 of NumPy across the grid.
**Learn first:** RMSNorm and SwiGLU in plain maths. Quiz: Why does RMSNorm skip the mean subtraction that LayerNorm does? Note: techniques/attention-variants.md §3.1 (block context).

### ULIE-111b: CPU reference kernels: RoPE and GQA attention
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.2 | L | 111a | FR-G02, AR-03, FR-M05, FR-M06, FR-M01 |

**Goal:** RoPE with the `default` cos/sin table and naive causal attention with GQA, as CPU references.
**Steps:**
- RoPE with the `default` table builder. Rotate-half and interleaved layouts are a parameter, never guessed.
- Naive attention with causal mask and GQA through an `n_kv_heads` parameter (MHA and MQA are special cases).
- Check against NumPy fixtures over a shape grid.

**Done when:** `ctest -R kernel_ref_attn_` passes on all 4 CI runners, within 1e-5 of NumPy. The RoPE tests prove that rotate-half and interleaved give different results and that each matches its own reference. The GQA grid includes n_kv_heads = n_heads, 1 and n_heads/2.
**Learn first:** RoPE and GQA in plain maths. Quiz: (1) In GQA with 16 query heads and 8 KV heads, which KV head does query head 5 use? (2) Why must the RoPE pair layout never be guessed? Note: techniques/attention-variants.md §3.1 and quiz §11.

### ULIE-112: GEMM through OpenBLAS or oneDNN
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.2 | M | 110 | FR-G04, BC-18, AR-23 |

**Goal:** one GEMM op, backed by OpenBLAS or oneDNN on x86 and by a portable fallback elsewhere, tested against the reference.
**Steps:**
- Add a naive reference GEMM.
- Add a library entry, pinned by hash and built from source, or a system package recorded in the SBOM and the dependency list.
- Register both. The library ranks higher.
- Run a shape grid that includes Qwen3-0.6B's projection shapes and M=1 (decode).

**Done when:** `ctest -R gemm_` passes on all 4 runners, within relative tolerance 1e-4 of the reference. The selection is logged, and a test checks the log line.
**Learn first:** GEMM vs GEMV, and why decode (M=1) is memory-bound. Quiz: For a 1024×3072 FP32 weight at M=1, how many bytes are read per FLOP? Note: engines/llama-cpp.md §7, and engines/llamafile.md §3-§4 (tinyBLAS CPU matmul).

### ULIE-113: AVX2 hot kernels and the AVX2 gate
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.2 | M | 111a, 140 | FR-G02, BC-18, BC-19 |

**Goal:** AVX2 versions of the hot elementwise ops, ranked above the reference on x86. The portable code still passes on arm64, Windows and macOS. **This is Must (BC-18), so it stays in M1.**
**Steps:**
- AVX2 RMSNorm, softmax, SwiGLU and F16→F32 convert.
- Gate each with `supports()` on the AVX2 cap.
- On x86 without AVX2, refuse at start with a typed "unsupported platform" error (exit code 3 once ULIE-129 lands).
- Build with per-function target attributes, so one binary still runs everywhere.

**Done when:** `ctest -R kernel_avx2_` matches the reference within 1e-5. On the macOS and arm64 runners the reference path is selected and the tests pass. A test with the AVX2 cap forced off on x86 gets the unsupported-platform error.
**Learn first:** SIMD lanes, and horizontal sums vs vertical ops. Quiz: How many FP32 values fit in one AVX2 register? Why is a horizontal reduction slow? Note: engines/llama-cpp.md §4, engines/llamafile.md §4.

### ULIE-114a: Safetensors reader with mmap
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.3 | L | 105, 108 | FR-M31, AR-06, AR-12 |

**Goal:** our own memory-mapped safetensors reader for well-formed files.
**Steps:**
- Parse the 8-byte length and the JSON header. Return typed errors, never a crash.
- mmap the file (POSIX and Windows) through an RAII handle.
- Accept F32, F16, BF16 and the integer dtypes.

**Done when:** `ctest -R safetensors_read_` passes on all 4 runners. Shapes and checksums for every tensor of the tiny model match the ULIE-108 dump.
**Learn first:** the safetensors layout (8-byte length, JSON header, raw data), and mmap with page-cache sharing. Quiz: Why can two processes mmap the same weights and use the RAM only once? Note: engines/llama-cpp.md §4 (GGUF loading and mmap), and domains/model-formats-and-loading.md.

### ULIE-114b: Safetensors strictness rules and malformed corpus
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.3 | M | 114a | NFR-S03, AR-12 |

**Goal:** the reader follows every NFR-S03 rule, and a malformed corpus proves it.
**Steps:**
- Header ≤ 100 MB and starts with `{`. No duplicate keys. Only allowed fields. Dtype allow-list. Tensor-count cap.
- Checked arithmetic for `dtype_size × product(shape)`. Offsets must be in bounds, non-overlapping and contiguous (no holes).
- Each error names the file and the tensor.
- Make `tests/fixtures/malformed/` with at least one file per rule (15 or more).

**Done when:** `ctest -R safetensors_strict_` passes. 100% of the malformed corpus is rejected, and each error names its rule.
**Learn first:** polyglot files and integer overflow in parsers. Quiz: Why does an unchecked `size × product(shape)` matter for security? Note: none in landscape. Read domains/security-and-supply-chain.md F2.

### ULIE-115: `WeightSource` and sharded checkpoints
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.3 | M | 114a | FR-M30, FR-M31, AR-06 |

**Goal:** a `WeightSource` interface hands out named tensors (dtype, shape, layout) from one or more safetensors shards.
**Steps:**
- Write the interface and the safetensors implementation.
- Read `model.safetensors.index.json` and check that every name maps to an existing shard.
- Add a rule to `tools/check_arch.sh`: no file under `src/backends/` or `src/ops/` includes the reader headers.

**Done when:** `ctest -R weightsource_` passes on a 2-shard tiny fixture, with the same tensors as the single-file version. `tools/check_arch.sh` passes, and a planted include fixture fails it.
**Learn first:** interface segregation, and why backends must never parse files. Quiz: What breaks when GGUF is added if backends read safetensors directly? Note: engines/llama-cpp.md §3 (model loader vs backends).

### ULIE-116a: Pickle refusal, converter and no-code rule
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.3 | M | 114a | NFR-S01, NFR-S02, FR-M34, UC-09 |

**Goal:** pickle files are refused, an offline converter exists, and no input can select code or a revision.
**Steps:**
- The loader refuses `.bin`, `.pt`, `.pth` and `.ckpt` with a typed error pointing to the converter.
- Write `tools/convert_to_safetensors.py` (PyTorch ≥ 2.6, prints a trust warning).
- Add a test that no config key can select code or a revision outside the model location.

**Done when:** `ctest -R pickle_refusal_` passes: a directory with `pytorch_model.bin` gets the refusal error (the CLI exit-4 check is in ULIE-129). After a converter round-trip on the tiny model, every tensor checksum matches the ULIE-108 dump.
**Learn first:** why pickle can run code. Quiz: Why is `weights_only=True` not enough for ULIE? Note: none in landscape. Read domains/security-and-supply-chain.md F2.

### ULIE-116b: Fuzz targets for safetensors and config.json
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.3 | M | 114b, 118a, 104 | NFR-S04 |

**Goal:** the safetensors header and offsets and the `config.json` normaliser are fuzzed in CI (the M1 part of NFR-S04).
**Steps:**
- Add two libFuzzer targets with ASan and UBSan, seeded from the malformed corpus and real configs.
- Run them through ClusterFuzzLite: a short run on every PR and a longer scheduled run.
- Every crash is fixed and added to the regression corpus. Fuzz hours are logged.

**Done when:** the ClusterFuzzLite PR job (at least 5 minutes per target) finds 0 crashes. `ctest -R fuzz_regression_` replays the corpus cleanly.
**Learn first:** coverage-guided fuzzing. Quiz: Why seed a fuzzer with valid files? Note: none in landscape. Read domains/security-and-supply-chain.md F10.

### ULIE-117: `repo@commit` resolution and SHA-256 manifest
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.3 | M | 115 | FR-M33, NFR-S09, NFR-S10 |

**Goal:** models can be named `repo@<full commit>`, are resolved from the standard HF cache, and are hash-checked before first use.
**Steps:**
- Resolve to `snapshots/<commit>/` under the HF cache. Warn on a branch name and log the resolved commit.
- Check each weight file's SHA-256 against the LFS hash in the cache.
- Cache the result in a manifest (path, size, sha256, revision, format version). Later starts check only size and mtime unless `--reverify` is given.
- No network and no downloader. A missing file is an error naming the file.

**Done when:** `ctest -R model_location_` passes on a prepared fake HF cache. A flipped byte blocks loading. A second start skips hashing. `@main` warns. A missing file names the file.
**Learn first:** content addressing and git-LFS pointers. Quiz: Why pin a commit and not a branch? Note: none in landscape. Read domains/security-and-supply-chain.md F3.

### ULIE-118a: Config normaliser and refusal rules
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.4 | M | 105, 106 | FR-M21, FR-M22, FR-M05, UC-08 |

**Goal:** `config.json` becomes one `ModelConfig`, and anything that changes the maths but is not built yet stops the load.
**Steps:**
- Normalise sizes, `rope_scaling`/`rope_type`/`rope_parameters`, `layer_types`, `sliding_window` and `tie_word_embeddings`.
- Only RoPE `default` is accepted at M1. `linear`, `llama3`, `yarn` (M4), `longrope`, `dynamic` and `mrope` are refused, naming the key.
- An unknown architecture stops the load with a one-line diagnostic that lists what is supported (UC-08). Ignored keys are logged at debug.

**Done when:** `ctest -R config_norm_` passes. Edited configs (unknown architecture, `rope_type: longrope`, `rope_type: yarn`) each fail with the key named. Known-harmless keys (`use_cache`) are ignored.
**Learn first:** why one normalised config beats per-family `if`s. Quiz: Which of these keys changes the maths: `torch_dtype`, `rope_theta`, `use_cache`? Note: engines/llama-cpp.md §3 (`llama-arch` registry), and domains/model-architectures.md.

### ULIE-118b: Architecture registry and Qwen3 entry
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.4 | L | 118a, 115 | FR-M20, FR-M32, FR-M06, FR-K10, NFR-S03 |

**Goal:** a registry maps the `architectures` string to one entry: weight-name map, layer builder, RoPE layout and per-layer cache spec.
**Steps:**
- Registry keyed by `architectures` string. Many strings may share one builder.
- Qwen3 entry: name map (QKV, gate-up, QK-norm, tied embeddings), RoPE layout, and a cache spec with kind `PagedKV` for every layer (the enum also lists SlidingKV, Latent and State).
- Check shapes and the shard index against the config before copying any data. Report missing, extra or wrongly shaped tensors by name.

**Done when:** `ctest -R registry_model_` passes. Qwen3-0.6B loads through the registry. Fixtures with a missing tensor, an extra tensor and a wrong shape each fail with the tensor named.
**Learn first:** the registry pattern. Quiz: Why does Qwen3 need QK-norm in the name map but Llama does not? Note: engines/llama-cpp.md §3, engines/vllm.md §9 (hybrid KV coordinator row, per-layer cache spec).

### ULIE-118c: `generation_config.json` and licence allow-list
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.4 | M | 118a, 119a, 108 | FR-M26, FR-M44 |

**Goal:** EOS ids come from `generation_config.json` (several allowed), and test configs use only allow-listed models.
**Steps:**
- Read EOS ids. When the file is missing, fall back to the tokenizer's special tokens.
- Sampling defaults from the file are Should. Add them only if time allows.
- Log the model licence. Test configs that name a model outside `tools/models_allowlist.yaml` are refused, unless the config is marked "comparison".

**Done when:** `ctest -R gen_config_` passes: two EOS ids are read, the fallback works with no file, and a non-allow-listed test config is refused.
**Learn first:** why models have several EOS tokens. Quiz: Why does an instruct model stop on `<|im_end|>` and not only `<|endoftext|>`? Note: none in landscape. Read domains/licensing-and-maintainability.md.

### ULIE-119a: Rust tokenizer shim and `Tokenizer` interface
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.5 | L | 101 | FR-M50, NFR-S25 |

**Goal:** HF tokenizers (the Rust crate `tokenizers = "=0.23.2"` (crates.io latest stable, 2026-09-03; 0.23.3 was Python-only)) is called through our own small Rust `extern "C"` shim, behind a C++ `Tokenizer` interface.
**Steps:**
- Write a `tokenizer-shim` crate with `Cargo.lock` committed and an exact `=0.23.2` pin (0.23.3 was Python-only). Expose load, encode, decode, special tokens, vocab size and free functions.
- The C++ `Tokenizer` class owns the handle (RAII). Errors cross the boundary as codes. Panics are caught with `catch_unwind`.
- Add a `decode_stream` stub API (ULIE-120 fills it in).

**Done when:** on Linux x86-64, `ctest -R tokenizer_smoke_` encodes and decodes "Hello, world" for Qwen3-0.6B with the HF ids, and an invalid `tokenizer.json` returns an error code (no crash).
**Learn first:** C ABI and FFI ownership rules (who frees what), and BPE in one page. Quiz: Why must a Rust panic never cross `extern "C"`? Note: none in landscape. Read adr/0006 and decisions D11.

### ULIE-119b: Shim build on all four runners
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.5 | M | 119a, 102, 103a | FR-M53, DP-05, NFR-S25 |

**Goal:** the shim builds from CMake with a pinned Rust toolchain on Linux x86-64, Linux arm64, Windows and macOS.
**Steps:**
- Build with Corrosion or a custom command. The pinned Rust toolchain is in `toolchain.lock` and `rust-toolchain.toml`.
- Add a CI check that fails when `Cargo.lock` is missing or not up to date (`cargo build --locked`).
- Add `cargo-cyclonedx` output to the SBOM.
- If a platform cannot build the shim, record a decision and use tokenizers-cpp behind the same interface (DP-05).

**Done when:** `ctest -R tokenizer_smoke_` is green on all 4 CI runners. The SBOM lists the Rust crates. Deleting `Cargo.lock` in a test makes the lockfile check fail.
**Learn first:** cross-platform Rust builds and static linking. Quiz: Why commit `Cargo.lock` for a binary but not always for a library? Note: none in landscape. Read adr/0018.

### ULIE-120: Golden-id corpus and streaming decode
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.5 | M | 119b, 108 | FR-M51, FR-M52, FR-M53, TB-12 |

**Goal:** a fixed text corpus encodes to exactly the HF token ids and decodes back, and streaming decode never emits broken UTF-8.
**Steps:**
- Build a corpus: English/ASCII, CJK, Hindi, Tamil, code, emoji, whitespace runs, and special and added tokens such as `<|im_start|>`.
- Make fixtures with ULIE-108.
- Write `decode_stream`, which holds back incomplete UTF-8 sequences.
- Add a CI rule: a PR that bumps `tokenizers` must pass the golden test.
- The chat-template part of TB-12 waits for FR-M60 (M2, ULIE-235). See open point O-3.

**Done when:** `ctest -R tokenizer_golden_` shows 0 mismatches on all 4 runners. A streaming test with emoji split across tokens never yields invalid UTF-8.
**Learn first:** UTF-8 byte sequences and byte-level BPE. Quiz: Why can one emoji span three tokens? Note: none in landscape. Read domains/model-formats-and-loading.md (tokenizer section).

### ULIE-121a: Qwen3 forward pass on CPU, tiny model
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.4 | L | 111b, 112, 118b, 108 | FR-M01, FR-M24, FR-M40 |

**Goal:** one full forward pass of the Llama-layout block, built from registry ops, matches HF logits on the tiny random Qwen3 model.
**Steps:**
- The model interface takes flattened tokens and positions (no batch dimension), with a separate `embed()` step. The `inputs_embeds` hook is Should.
- Compute logits only for the positions that need them (the last token here).
- Block: RMSNorm → QKV → QK-norm → RoPE → GQA attention → o_proj → residual → RMSNorm → SwiGLU → residual.
- Add a per-layer debug dump to find the first diverging layer.

**Done when:** `ctest -R golden_qwen3_tiny` passes in CI on all 4 runners (max abs logit diff ≤ 1e-4).
**Learn first:** a transformer decoder block end to end, and what QK-norm adds. Quiz: Why compute logits only for the last position during prefill? Note: techniques/attention-variants.md §3.1, §9.

### ULIE-121b: Real-model golden tests (Qwen3-0.6B, SmolLM2-135M)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.4 | M | 121a, 114a | FR-M40, FR-M70, TB-10, UC-01 |

**Goal:** Qwen3-0.6B in FP32 on CPU matches the HF last-token logits within ~1e-4. CI also covers a small real model.
**Steps:**
- Load BF16 weights, widen to FP32, and log the effective dtype.
- Map `LlamaForCausalLM` to the same builder and add SmolLM2-135M (Apache-2.0, on the CI allow-list) as the real-weight CI model (TB-10).
- Add a scheduled CPU CI job that runs the Qwen3-0.6B golden test.

**Done when:** `ctest -R golden_smollm2_135m` passes in CI. On the laptop and in the scheduled job, `ctest -R golden_qwen3_06b` gives max abs logit diff ≤ 1e-4 for every fixture prompt.
**Learn first:** why real weights find bugs that random weights miss. Quiz: Which bug would a tiny random model hide (hint: tied embeddings, scales)? Note: techniques/attention-variants.md §9.

### ULIE-122: Tiny-random test per registry entry
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.4 | S | 121a | FR-M41, FR-M06 |

**Goal:** every registry entry has a seconds-fast tiny-random golden test, enforced by a CI check.
**Steps:**
- Add `tools/check_tiny_tests.sh`. It lists registry entries and fails if one has no tiny test.
- Add a negative test: swapping the RoPE layout makes the golden test fail.

**Done when:** `tools/check_tiny_tests.sh` passes. Removing the Qwen3 tiny fixture makes it fail. `ctest -R golden_rope_swapped` passes (it expects the mismatch).
**Learn first:** negative tests (proving the test can fail). Quiz: What does a golden test that cannot fail tell you? Note: none in landscape. Read domains/testing-and-benchmarking.md.

### ULIE-123: Simple KV cache, prefill and decode
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.6 | M | 121a | FR-D01, FR-K10 |

**Goal:** a contiguous per-request KV cache, filled by prefill and read by decode, laid out under the per-layer cache spec.
**Steps:**
- Size the KV cache from the spec (layers × KV heads × head dim × max tokens × 2).
- Prefill writes all prompt K and V. Decode appends one token per step.
- Attention reads from the cache with real positions.
- Keep the interface ready for paging in M3 (block table later, not now).

**Done when:** `ctest -R prefill_decode_` passes. Logits after prefill plus N decode steps equal one full forward pass over all tokens, max abs diff ≤ ~1e-4 in FP32.
**Learn first:** why the KV cache exists and how big it is. Quiz: KV bytes per token for Qwen3-0.6B in FP32 (28 layers, 8 KV heads, head dim 128)? Note: techniques/paged-attention.md §1, §3.1.

### ULIE-124: Sampler in one documented order, seeded per request
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.6 | M | 105 | FR-D02, FR-D03, FR-D04, TB-14 |

**Goal:** greedy, temperature, top-k, top-p and min-p run on FP32 logits in the documented order, with a per-request seeded RNG.
**Steps:**
- Order: masks and bias → penalties (stub; FR-D09 is M2) → temperature → top-k → top-p → min-p → draw. Temperature 0 means argmax.
- Give each request its own RNG stream from its `seed`, or a random seed when none is given.
- Write the order in `docs/sampling.md` and in a code comment.

**Done when:** `ctest -R sampler_` passes. Masks are checked exactly on fixed logits. A chi-square test on 10k samples vs softmax(logits/T) gives p > 0.01. The same seed twice gives the same tokens. Interleaving another request does not change the draws. A greedy case matches HF `generate`.
**Learn first:** top-k vs top-p vs min-p, and why order matters. Quiz: Apply top-k=2 then top-p=0.5 to [0.5, 0.3, 0.2]. What is left? Note: engines/llama-cpp.md §3 step 8 (sampler chain).

### ULIE-125: Stop tokens and stop strings
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.6 | M | 124, 120, 118c | FR-D06, FR-D07, FR-M26 |

**Goal:** generation stops on EOS ids, `stop_token_ids`, `max_tokens`, the context limit, and stop strings that span token boundaries.
**Steps:**
- Check token ids before detokenizing.
- Match stop strings on decoded text, holding back (longest stop − 1) characters while streaming.
- Leave stop text out of the output by default.
- Report the finish reason: stop, length or context.

**Done when:** `ctest -R stop_` passes, with one test per condition, a model with two EOS ids, and stop strings spanning 2 and 3 tokens that never leak. Qwen3-0.6B stops on each EOS id in its `generation_config.json`.
**Learn first:** why stop strings need hold-back in streaming. Quiz: With stops "END" and "\n\n", how many characters must be held back? Note: engines/llama-cpp.md §3 step 9.

### ULIE-126a: Config key table and precedence
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.7 | M | 106 | DP-45, DP-46, DP-49, NFR-LG03 |

**Goal:** every key has three spellings (`--key`, `ULIE_KEY`, YAML `key`), precedence is CLI > env > file > default, and unknown keys fail before model load.
**Steps:**
- Write one key table: name (hyphens, dots for groups), type, default, secret flag, description.
- Parse flags with CLI11 and read `ULIE_*` env vars.
- An unknown key or a bad value exits 2, naming the key, the input and the nearest valid key.
- Wire `log.level`.

**Done when:** `ctest -R config_precedence_` passes, with one key set in all places and a negative test per input. `ulie generate --bogus-key 1` exits 2 in under 1 s without loading a model.
**Learn first:** 12-factor config. Quiz: With `ULIE_LOG_LEVEL=debug` and `--log-level warn`, which wins? Note: none in landscape. Read adr/0013 and decisions D18.

### ULIE-126b: Strict YAML file and `version:` key
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.7 | M | 126a | DP-47, DP-48, DP-50 |

**Goal:** the optional YAML file (`--config` or `ULIE_CONFIG`) is read with strict types and must carry a version.
**Steps:**
- Read with yaml-cpp (pinned). Implicit YAML conversions (`no`, `on`, `~`) are errors.
- Require `version:`. A missing or unknown version is an error. The upgrade path (Should) waits for M5.

**Done when:** `ctest -R config_yaml_` passes: the type traps, missing version and unknown version each exit 2 with a clear message.
**Learn first:** why YAML's implicit typing is dangerous ("the Norway problem"). Quiz: What does `country: NO` become in YAML 1.1? Note: none in landscape. Read adr/0013.

### ULIE-126c: Secrets, `effective_config`, `--print-config`, `--help`
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.7 | M | 126a | NFR-S24, NFR-LG20, DP-52, DP-53, UC-12 |

**Goal:** secrets come only from env or files, and the user can see every key's final value and source.
**Steps:**
- Secrets (HF token at M1) are accepted only from env or a `*_file` path. A secret as a flag or as a plain YAML value exits 2.
- Write the `effective_config` log line with value and source. Secrets show as `"***"`.
- `ulie <command> --print-config` prints the same data and exits without loading a model.
- `--help` lists every key with its env var name, type and default.

**Done when:** `ctest -R config_secrets_` and `ctest -R cli_print_config_` pass. A test checks that `--help` covers every key in the table.
**Learn first:** where secrets leak (flags in `ps`, logs, YAML in git). Quiz: Why is a secret passed as a flag visible to other users? Note: none in landscape. Read domains/security-and-supply-chain.md F8.

### ULIE-127: Device selection, dtype resolution, `model_loaded` line
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.7 | M | 126a, 110, 118b | BC-13, BC-16, AR-05, NFR-LG18, FR-M70, FR-E04 |

**Goal:** `--device cpu|auto` and `--dtype auto` pick explicitly, log every choice and every skipped device, and never change precision silently.
**Steps:**
- `auto` logs its pick and each skipped device with the reason. Nothing assumes device 0.
- On CPU, widen BF16 and FP16 to FP32 by default and log it. FP32 accumulation in reductions (FR-E04). FP16-weight / FP32-compute is an opt-in variant.
- Write the `model_loaded` line: model, revision, architecture, format, effective backend, device, weight and KV dtype, load time, memory split. Any change from the request is logged at `warn`.

**Done when:** `ctest -R device_select_` passes with mocked devices and dtype × fake-caps cases. The `model_loaded` line passes the schema test.
**Learn first:** "no silent fallback" and why it matters for honest numbers. Quiz: Why log the effective dtype and not the requested one? Note: none in landscape. Read adr/0005.

### ULIE-128: Memory estimate before load
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.7 | S | 127 | NFR-R01, FR-A42 |

**Goal:** ULIE prints weights + KV + workspace before loading, and stops cleanly when the model cannot fit.
**Steps:**
- Estimate from `ModelConfig`, dtype and max context.
- Add a `--memory-budget` test flag.
- The error states memory needed, memory free and possible fixes (smaller context, FP16 weights). It maps to exit 5 (the CLI test is in ULIE-129).

**Done when:** `ctest -R mem_estimate_` passes. The estimate is within 10% of measured RSS for the tiny model. A load with a 100 MB budget returns the out-of-memory error with the message.
**Learn first:** a memory budget for inference. Quiz: For Qwen3-0.6B in FP32 at 4k context, which is bigger, weights or KV? Note: techniques/paged-attention.md §3.1, and domains/memory-and-kv-cache.md.

### ULIE-129: `ulie generate`
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.7 | M | 123, 125, 127, 128, 116a | FR-A38, FR-A42, UC-01, NFR-LG01 |

**Goal:** `ulie generate` runs one prompt or a JSONL file of prompts and writes text or JSON Lines, with stable exit codes.
**Steps:**
- Input: `--prompt`, or `--input file.jsonl` with `prompt` and sampling fields. `messages` waits for chat templates (FR-M60, M2, ULIE-235). See open point O-3.
- Output: text or JSONL on stdout. Logs go only to stderr.
- Exit codes 0-5, documented in `docs/cli.md`.
- Add one CLI test per exit code: 2 for `--bogus-key`, 3 for AVX2 forced off, 4 for a pickle-only directory, 5 for `--memory-budget 100MB`.

**Done when:** a CI test runs `ulie generate --model <tiny> --prompt "Hi" --temperature 0` and gets the HF tokens. `ctest -R cli_exit_` covers codes 0-5. The stdout-only-text check passes.
**Learn first:** a CLI as a contract (exit codes, stdout vs stderr). Quiz: Why should "bad config" (2) and "load failure" (4) have different codes? Note: engines/llama-cpp.md §6 (`llama-cli`).

### ULIE-130: `ulie info` and `--json`
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.7 | M | 126a, 140, 110, 118b | BC-09, BC-10, BC-04, NFR-SC33, DP-16 |

**Goal:** `ulie info` reports build, toolchain, CPU features and a per-device verdict without loading weights. `--json` gives a versioned schema.
**Steps:**
- The first line is the `--version` output (DP-16). Blocks: build, toolchain (from `toolchain.lock`), CPU (model, AVX2/AVX-512/NEON, cores, RAM), devices with a verdict.
- `ulie info --model <m>` resolves the op table from the config only and prints the chosen implementation per op (BC-04).
- Exit 0 if at least one device is usable.
- Write `docs/schema/info.v1.json` and check against it in CI.

**Done when:** snapshot tests with a mocked CPU pass. In CI, `ulie info --json | python -m jsonschema -i /dev/stdin docs/schema/info.v1.json` passes (run the check in tools/ CI, not in the binary). `ctest -R info_model_ops_` passes.
**Learn first:** why the environment is part of every benchmark result. Quiz: Which three fields would explain a 30% speed change between two runs? Note: none in landscape. Read domains/testing-and-benchmarking.md.

### ULIE-131: Secret canary and text log format
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.7 | S | 126c, 129, 130 | NFR-LG16, NFR-S24, NFR-LG04 |

**Goal:** no secret ever reaches a log, and `log.format: text` gives a readable form with the same fields (Should).
**Steps:**
- Canary test: set a unique random fake HF token through env and through a file, run generate, info and `--print-config`, then grep all output.
- Add a text formatter that keeps the same fields (Should).

**Done when:** `ctest -R log_canary_` finds 0 canary hits. The same event in JSON and text format holds equal field values.
**Learn first:** canary tokens. Quiz: Why a unique random canary rather than "secret123"? Note: none in landscape. Read domains/security-and-supply-chain.md F4 and F8.

### ULIE-132: Correctness suite on Qwen3-0.6B
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.8 | M | 129, 121b | NFR-P03, FR-M40, UC-01, G-07 |

**Goal:** an accuracy gate: ≥ 99% greedy match at batch 1 and logprobs within tolerance vs HF, on a fixed prompt set.
**Steps:**
- Fix a set of at least 50 prompts, with fixtures from ULIE-108.
- Run greedy for 64 tokens per prompt. Compare tokens and top-k logprobs.
- Run the tiny-model version in CI and the full Qwen3-0.6B on the laptop (`tools/run_correctness.sh`).
- Write `results/correctness/<date>-<commit>.json` (versioned format). ULIE-134a enforces the gate.

**Done when:** `tools/run_correctness.sh --model Qwen/Qwen3-0.6B@<commit>` reports ≥ 99% greedy match and a max logprob diff within tolerance, and the file is committed.
**Learn first:** why greedy match can differ while the model is still correct (near-ties). Quiz: Two logits differ by 1e-6 and FP32 noise is 1e-5. What happens to greedy match? Note: none in landscape fits. Read domains/testing-and-benchmarking.md and adr/0021.

### ULIE-133a: Results layout and `environment.json`
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.8 | S | 130 | NFR-P02, NFR-SC33, DP-69 |

**Goal:** the honest-measurement folder layout exists, and every format we own carries a version.
**Steps:**
- Define `results/<ref>/<date>-<name>/`: raw CSV/JSON, `environment.json` (from `ulie info --json`, with the toolchain), and a `README` with settings fixed before the run.
- Results JSON and `environment.json` carry `format_version`. Readers refuse unknown versions.
- Write `tools/check_results.py`.

**Done when:** `tools/check_results.py tests/fixtures/results_ok` exits 0. The `results_bad_version` and `results_missing_env` fixtures exit non-zero.
**Learn first:** reproducible results. Quiz: Why fix the settings before the run, not after? Note: none in landscape. Read docs/benchmarking.md.

### ULIE-133b: STREAM and GEMM probes, roofline
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.8 | M | 133a, 112 | NFR-P04, TB-24 |

**Goal:** measured copy bandwidth and GEMM peak on REF-C, plus a roofline script.
**Steps:**
- Write a STREAM-style copy/triad probe (multi-threaded, pinned threads).
- Write a GEMM peak probe on the chosen BLAS.
- Write a roofline script: decode tokens/s ceiling = bandwidth / bytes per token.

**Done when:** `tools/probe_ref_c.sh` writes `results/ref-c/<date>-probes/` with bandwidth (GB/s), GEMM GFLOP/s and `environment.json`, and `tools/check_results.py` passes on it.
**Learn first:** the roofline model, and measured vs spec-sheet bandwidth. Quiz: At 40 GB/s measured and 3.0 GB of FP32 weights (Qwen3-0.6B with tied embeddings), what is the decode ceiling in tokens/s? Note: engines/llama-cpp.md §7.

### ULIE-134a: `ulie bench` and the accuracy gate
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.8 | M | 133a, 129, 132 | FR-A40, TB-23, NFR-P03 |

**Goal:** `ulie bench` reports prefill and decode tokens/s (median and min-max over `-r` runs, warm-up excluded) and refuses to write results without a passing correctness file.
**Steps:**
- pp512 / tg128 by default, `-r 3`, warm-up reported on its own.
- Output JSON or CSV plus `environment.json`.
- The publish step refuses when no passing correctness file exists for the same commit and config.

**Done when:** `ulie bench --model <tiny> -p 512 -n 128 -r 3 -o json` passes the output schema test in CI. `ctest -R bench_gate_` shows the refusal without a correctness file.
**Learn first:** median vs mean, and why warm-up is excluded. Quiz: Why report min-max and not only the median? Note: engines/llama-cpp.md §6-§7 (`llama-bench` pp512/tg128).

### ULIE-134b: First REF-C decode number
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.8 | S | 134a, 133b, 123 | NFR-P01, NFR-P02, NFR-P20, UC-17 |

**Goal:** the first REF-C number is published as a % of measured STREAM bandwidth, met or missed.
**Steps:**
- Run the FP32 and FP16-weight variants on the laptop.
- State met or missed against the 50% target (NFR-P20, Should), with the reason for any miss.

**Done when:** `results/ref-c/<date>-decode/` is committed and `tools/check_results.py` passes on it. Its README states the % of the roofline, even when that is a miss.
**Learn first:** publishing misses. Quiz: Why is a published miss worth more than a tuned hit? Note: engines/llama-cpp.md §7.

### ULIE-134c (optional, Should): per-merge CPU regression check
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.8 | S | 134b | NFR-P30 |

**Goal:** a laptop script runs the bench on each merge and flags a drop of more than 10%.
**Steps:**
- `tools/bench_regress.sh` compares against the last committed REF-C result.

**Done when:** a run with an injected 20% slowdown (a sleep in a test build) is flagged, and a normal run is not.
**Learn first:** noise vs regression. Quiz: Why must the threshold be larger than run-to-run noise? Note: engines/llama-cpp.md §7.

### ULIE-135a (optional, Could): GPT-2 warm-up model
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.4 | L | 121a | FR-M12 |

**Goal:** GPT-2 (124M) runs as a second registry entry. Learning only, never the default.
**Steps:**
- Add LayerNorm, GELU and learned-position kernels with CPU references.
- Add the registry entry, handling the transposed Conv1D weights.

**Done when:** `ctest -R golden_gpt2` passes (max abs logit diff ≤ 1e-4).
**Learn first:** LayerNorm vs RMSNorm, and learned vs rotary positions. Quiz: Why does GPT-2 need a transposed weight? Note: techniques/attention-variants.md §4 (history).

### ULIE-135b (optional, Could): own byte-level BPE
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.5 | L | 120, 135a | FR-M56 |

**Goal:** a hand-written byte-level BPE passes the same golden-id test. Never the default.
**Steps:**
- Write the BPE with merges and the byte-to-unicode map behind `Tokenizer`.

**Done when:** `ctest -R bpe_own_golden` gives 0 id mismatches on the GPT-2 vocab over the golden corpus.
**Learn first:** BPE merges step by step. Quiz: Encode "low" by hand with merges [l o → lo, lo w → low]. Note: none in landscape.

### ULIE-137: Build reproducibility checks
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.1 | M | 102, 119b | DP-01, DP-02, DP-03, DP-04, DP-07, UC-19 |

**Goal:** anyone can build ULIE from a fresh clone in two commands, offline, with no GPU toolkit and no Python.
**Steps:**
- Fresh-clone CI job on all 4 runners: `cmake --preset cpu-release && cmake --build --preset cpu-release && ctest --preset cpu-release`.
- Offline job: fetch once, then build with `FETCHCONTENT_FULLY_DISCONNECTED=ON` and `cargo --offline` under `unshare -rn`.
- No-Python job: build and run `ulie --version` in a container with no Python installed.
- Add a preset-list test that fails if a required preset is missing. The CPU runners have no CUDA installed.

**Done when:** the `fresh-clone`, `offline-build` and `no-python` CI jobs are green. `ctest -R presets_list_` passes.
**Learn first:** hermetic builds. Quiz: Why does an offline build catch hidden downloads? Note: none in landscape. Read domains/deployment-and-environments.md F7-F8.

### ULIE-138: Licence and repo hygiene
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.1 | M | 103a | DP-64, DP-65, DP-66, DP-67, DP-68, AR-22 |

**Goal:** licences are checked by machine, and the repo never holds model weights.
**Steps:**
- Add `LICENSE` and `NOTICE`, plus `SPDX-License-Identifier: Apache-2.0` in every source file. Run `reuse lint` in CI.
- `tools/check_licences.py` checks the dependency list and the SBOM against the ADR-0022 policy table. It fails on a Block-class licence or a missing field (licence, version, URL, hash).
- Copied code needs an origin comment and an entry in `THIRD_PARTY_NOTICES`.
- Fail on `.safetensors`, `.gguf`, `.bin` or `.pt` files in the tree outside `tests/fixtures/`.
- Fail if the SBOM lists a database client (AR-22).

**Done when:** `reuse lint` and `tools/check_licences.py` pass in CI. Fixtures with a GPL dependency, a missing hash field and a stray `.safetensors` each make their check fail.
**Learn first:** permissive vs copyleft licences. Quiz: Why can an Apache-2.0 project not link a GPL library and ship it? Note: none in landscape. Read adr/0022.

### ULIE-139: Test infrastructure and traceability
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.8 | M | 102 | TB-01, TB-02, TB-03, TB-07 |

**Goal:** the test suite runs offline, is labelled, blocks merges, and every Must ID maps to a test.
**Steps:**
- GPU tests carry CTest labels (`gpu`, `cuda`, `hip`). Add pytest for later API and sampling suites.
- CI runs the CPU suite with networking off after the fixture fetch step.
- Branch protection requires the CPU job. Add `tests/quarantine.txt`: each line links an issue, and quarantined tests still run.
- Add `tests/README.md` (ID → test → layer → runs on) and `tools/check_traceability.py --milestone M1`.

**Done when:** the `cpu-offline` CI job is green. `ctest -L gpu -N` lists only GPU tests. `tools/check_traceability.py` exits non-zero on a fixture with a missing Must ID and names that ID. (The full M1 pass is checked in ULIE-136.)
**Learn first:** traceability matrices and flaky-test policy. Quiz: Why is deleting a flaky test worse than quarantining it? Note: none in landscape. Read domains/testing-and-benchmarking.md.

### ULIE-140: CPU feature detection and `startup` line
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.2 | M | 106, 109 | BC-07, NFR-LG17 |

**Goal:** CPU capabilities are detected at start, behind a mockable interface, and logged in one `startup` line.
**Steps:**
- Detect AVX2, AVX-512 and NEON, plus cores and RAM, into `DeviceCaps` through a `CpuInfo` interface that tests can mock.
- `startup` line: version, git commit, build type, compiled backends, CPU features (devices come from M2).

**Done when:** `ctest -R cpu_detect_` passes with mocks. On the Linux runners, a CI step compares the detected ISA flags with `/proc/cpuinfo`. The `startup` line passes the log schema test.
**Learn first:** CPUID and why compile-time flags are not enough. Quiz: Why can a binary built with AVX2 crash on an older CPU? Note: engines/llamafile.md §3 (hardware probe).

### ULIE-141: No network at run time
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.7 | S | 129, 117 | DP-19, DP-22 |

**Goal:** ULIE makes no network calls and has no telemetry.
**Steps:**
- Run the smoke test under `unshare -rn` on Linux.
- Add a `tools/check_arch.sh` rule: no outbound HTTP client headers or libraries in `src/` (the M2 server is inbound only).

**Done when:** in CI, `unshare -rn ./build/cpu-release/ulie generate --model tests/fixtures/tiny --prompt Hi --temperature 0` exits 0. A planted `curl` include fixture fails the arch check.
**Learn first:** why "no phone home" matters for air-gapped users. Quiz: How would you prove a binary makes no network calls? Note: none in landscape. Read domains/deployment-and-environments.md F8.

### ULIE-142: Published support matrix (CPU rows)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.1 | S | 102, 119b | BC-25 |

**Goal:** `docs/support-matrix.md` lists each CPU platform, its tier, the CI job that proves it, the last tested date and the ULIE version.
**Steps:**
- Write the 4 CPU rows. "Designed for" rows say plainly that no code exists yet.
- Add `tools/check_support_matrix.py`. It fails on a row with no link or with a date older than the milestone start.

**Done when:** `tools/check_support_matrix.py` passes. A fixture row without a link makes it fail.
**Learn first:** tiers and evidence. Quiz: What makes a support claim honest? Note: none in landscape. Read adr/0008.

### ULIE-136: M1 write-up and exit review
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E1.8 | S | 101-134b, 137-142 | G-11, TB-28, AR-22, G-01, G-02, G-03, G-06, G-07, G-09 |

**Goal:** a write-up for v0.1-v0.3 is committed, and the 14 PRD 17.4 done-checks are ticked with evidence links.
**Steps:**
- Write `docs/writeups/m1.md`: concepts, design, tests, numbers, problems hit, trade-offs, what did not work.
- Add a checklist table: done-check → evidence (CI run, test name, results folder).
- Run `tools/check_traceability.py --milestone M1`. Review the goal rows (G-01 to G-09) against their child checks, and do the AR-22 no-database review.
- List open misses honestly (for example NFR-P20 if missed).
- Owner reviews and signs off.

**Done when:** `tools/check_traceability.py --milestone M1` exits 0, every PRD 17.4 row has an evidence link, and the owner signs off in the PR.
**Learn first:** none (review).

## 5. M2: GPU and API (v0.4-v0.6)
**Goal:** the official `openai` Python SDK streams a chat answer from `ulie serve` on a Kaggle T4.
**Versions:** v0.4 = 201-222 (CUDA backend, kernels, GPU CI, T4 probes); v0.5 = 223-228 (HIP compile, Qwen2.5, precision rules); v0.6 = 229-258 (server, API, security, metrics, fail-fast, T4 serving, first comparisons, close).
**Hardware:** Kaggle T4 (free); Modal T4 free credit for GPU CI. **Cost:** $0.
**Gate:** M1 closed. S0 and S1 recorded. S2 passed, or its fixes applied (ULIE-202).
**Size:** 58 tickets (7 S, 51 M on the coarser M2 scale): about 75 days, 109 at the upper bound.
**Parallel track:** 228-247, 253 and 254 need only the M1 CPU path. Do them on the laptop while waiting for Kaggle quota.
**If time runs short:** the Should-only work is 218 (penalties), the ROCTx step in 223, the TTFT target in 256 (NFR-P10) and the 10 s load target in 219 and 257 (NFR-P26).

| Epic | Tickets |
|---|---|
| E2.1 CUDA backend layer 1 | 201, 203, 204, 205, 206 |
| E2.2 GPU kernels, harness and GPU CI | 207-222 |
| E2.3 HIP portability | 202, 223 |
| E2.4 GPU models and precision | 224-228 |
| E2.5 OpenAI-compatible server | 229-241, 246, 252 |
| E2.6 Security at the door | 242-244 |
| E2.7 Logs, metrics, markers | 245, 247, 248 |
| E2.8 Fail-fast reliability | 249-251 |
| E2.9 Benchmarks and close | 253-258 |

### ULIE-201: CUDA build presets and the Kaggle T4 run loop
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.1 | M | M1 closed; S0 recorded | NFR-SC27, NFR-SC34, BC-12, DP-02 (CUDA) |

**Goal:** one command builds ULIE with CUDA and runs its GPU tests on a free Kaggle T4.
**Steps:**
- Add CMake presets `cuda13` and `cuda12`. Arch list: sm_75, sm_80, sm_86, sm_89, sm_90, plus PTX for the newest.
- Choose the primary preset from the S0 driver result. If the Kaggle driver is below 580, build CUDA 12.x for the T4 and record the choice in `docs/decisions.md` (NFR-SC34).
- Write `scripts/kaggle_run.sh`. It pushes the source, builds, runs `ctest -L gpu` and pulls the logs into `results/`.
- Show the build's compatibility contract (min driver, arch list, PTX) in `ulie --version` and `ulie info`.
- Extend the M1 preset-list test so it fails if `cuda12` or `cuda13` is missing.
**Done when:** `scripts/kaggle_run.sh --preset <primary>` finishes with `ctest -L gpu` green on a "device count ≥ 1" test. Both presets build in CI. `ulie info` shows the min driver and arch list. The preset-list test passes.
**Learn first:** the GPU execution model (SMs, warps, threads, global vs shared memory), fat binaries and PTX. Quiz: (1) Why does a CUDA 13 build fail on a 570 driver? (2) What does PTX for the newest arch buy you? (3) Why is the T4 sm_75, and what does it lack compared with sm_80? Note: no landscape note covers this. Read `docs/research/domains/hardware-and-accelerators.md`.

### ULIE-202: Close spike S2 and freeze the `gpu_compat.h` rules
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.3 | M | 201 | AR-07, NFR-SC30, BC-22 |

**Goal:** the S2 grid passes on the T4 and compiles with `hipcc`. The wrapper-header rules are written down before any real kernel.
**Steps:**
- Run the `spikes/s2-cuda-hip-one-source` test grid on a Kaggle T4 and save the output.
- Compile the same source with `hipcc --offload-arch=gfx942` in the ROCm dev container, run as a GitHub Actions job (this is what the S2 plan says).
- Fill in the results and "what broke" sections of `docs/spikes/s2-cuda-hip-one-source.md`. Its status today is "GPU runs not yet done".
- Move `vendor.h` to `src/kernels/gpu_compat.h`. Write the rules: no inline PTX, no literal 32, warp size comes from the header.
**Done when:** the S2 note's status is "Passed" (or "Failed, fallback chosen"), `spikes/s2-cuda-hip-one-source/lint.sh` exits 0, and the T4 grid log and the `hipcc` log are committed.
**Learn first:** warp (32 lanes) vs wavefront (64 lanes), and why `__shfl_*` reductions written for 32 lanes break on AMD. Quiz: (1) What goes wrong if a reduction loops `for (o = 16; o > 0; o /= 2)` on wave64? (2) Why ban inline PTX? Note: `docs/research/landscape/engines/llama-cpp.md` (its `vendors/hip.h` approach).

### ULIE-203: CUDA device report, `DeviceCaps` and lazy driver load
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.1 | M | 201 | BC-07, BC-09 (GPU), BC-13, NFR-R13, NFR-LG17 (devices), UC-08 (device), BC-08 (Should) |

**Goal:** at start-up, ULIE finds CUDA devices and versions without hard-linking the driver.
**Steps:**
- Load `libcuda.so` with `dlopen`. If that fails, mark CUDA "not available" and keep the reason (BC-08).
- Fill one `DeviceCaps` per device: name, sm, memory, driver and runtime versions, FP16 and BF16 flags.
- `--device auto` logs its pick and every skipped device with the reason. `--device cuda:N` is accepted.
- Add the devices to the `startup` log line and to `ulie info --json`, with a per-device verdict.
**Done when:** on the laptop, the CUDA build runs `ulie generate --device cpu`, and `--device cuda:0` exits with the one-line NFR-R13 message (not a loader error). On Kaggle, `ulie info --json` shows sm_75 and the driver version and exits 0. The snapshot tests with mocked CUDA queries pass.
**Learn first:** the driver API vs the runtime API, and why lazy loading lets one binary run on CPU-only machines. Quiz: (1) What fails if `libcuda.so` is linked directly and the machine has no driver? (2) Why log both the driver and the runtime version?

### ULIE-204: Caching allocator, tags and `memory_stats()`
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.1 | M | 203 | NFR-M08 (source), BC-21 |

**Goal:** device memory comes from one caching allocator that tracks weights, KV, workspace and free bytes.
**Steps:**
- Build a size-class caching allocator behind `Buffer`. No `cudaMalloc` in the hot path.
- Tag each allocation (weights, kv, workspace) and implement `Backend::memory_stats()`.
- Unit tests: block reuse, a fragmentation case, and stats that add up to the total.
**Done when:** `ctest -R allocator` passes on a CPU mock device and, through `scripts/kaggle_run.sh`, on the T4.
**Learn first:** why `cudaMalloc` and `cudaFree` are slow and synchronising, and how caching allocators work (the PyTorch style). Quiz: (1) Why does `cudaFree` stall the GPU? (2) What is the risk of never returning cached blocks? Note: `docs/research/landscape/techniques/paged-attention.md` §2 (fragmentation, as a contrast for M3).

### ULIE-205: Typed OOM error and memory split in the load line
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.1 | S | 204 | NFR-R02 (error type), NFR-LG18 (memory split) |

**Goal:** a device OOM becomes a typed error that fails only the caller, and the load line shows the memory split.
**Steps:**
- Map `cudaErrorMemoryAllocation` to a typed `OutOfMemory` status. Free nothing that belongs to other callers.
- Add weights, KV and workspace bytes from `memory_stats()` to the `model_loaded` line.
**Done when:** `ctest -L gpu -R oom` passes on the T4: a forced over-size allocation returns `OutOfMemory`, the process keeps running, and the next normal allocation succeeds. A log-schema test checks the memory fields.
**Learn first:** why OOM is recoverable but an illegal address is not. Quiz: (1) Why must OOM never leave a half-built buffer behind?

### ULIE-206: Streams, events and CUDA error classification
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.1 | M | 203 | NFR-R04, NFR-R05 |

**Goal:** streams and events are RAII objects, and every CUDA error is classified as sticky or recoverable.
**Steps:**
- Write move-only RAII `Stream` and `Event` classes.
- Write one `check_step()` that reads the error state at the step's sync point.
- Write a table of sticky and recoverable codes. Unknown codes count as sticky.
- Add unit tests over the table.
**Done when:** `ctest -R cuda_errors` passes, and on the T4 a test kernel with an illegal address is reported as sticky at the next sync.
**Learn first:** asynchronous launches, why a CUDA error shows up at a later call, and sticky context errors. Quiz: (1) Why check errors at the sync point and not after each launch? (2) Why must a sticky error end the process?

### ULIE-207: GPU CI job (Modal T4, Kaggle fallback) and results check
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | M | 201 | TB-05, TB-06 |

**Goal:** GPU-touching changes cannot merge without a green GPU run, and every GPU result in `results/` is checked in CPU CI.
**Steps:**
- Add a GitHub Actions job that runs `ctest -L gpu` on a Modal T4: weekly, and on any PR labelled `gpu`. Use only the free monthly credit.
- Make it a required check for PRs that touch `src/kernels/`, `src/backends/` or the model runner.
- Document the fallback: when Modal credit runs out, run `scripts/kaggle_run.sh` and commit its log as the PR's GPU evidence.
- Run `tools/check_results.py` (from ULIE-133a) in CPU CI on every commit that touches `results/`.
**Done when:** a test PR labelled `gpu` runs the Modal job green, the branch-protection rule lists it as required for those paths, and a commit with a broken `results/` folder fails CPU CI.
**Learn first:** what a scheduled GPU job proves and what it misses. Quiz: (1) Why gate only GPU-touching PRs and not every push?

### ULIE-208: Kernel CPU-twin grid harness
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | M | 202, 204 | AR-03, TB-08, BC-21, FR-G05 |

**Goal:** every GPU kernel is tested against its M1 CPU reference over a grid of shapes and dtypes.
**Steps:**
- Write a GoogleTest fixture. It builds inputs from a seed, runs the CPU twin and the GPU kernel, and compares them.
- Keep one written error limit per op and dtype in `tests/kernels/tolerances.yaml`.
- Write a grid generator: batch, heads, KV heads, head dim, sequence length, size 1, odd sizes, non-multiples of the block size, max head dim.
- Print one pass/fail line per op and shape, with the worst error (the llama.cpp `test-backend-ops` style). Label the tests `gpu`.
**Done when:** a dummy "copy" kernel passes `ctest -L gpu -R grid` on the T4 with at least 50 grid points, each printing a pass line, and a deliberately wrong kernel fails it.
**Learn first:** FP16 precision (10-bit mantissa), and absolute vs relative tolerance. Quiz: (1) Why is `atol` alone wrong for large values? (2) Why test size 1 and odd sizes?

### ULIE-209: cuBLAS GEMM behind the GEMM op
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | M | 208 | FR-G04 (CUDA), FR-E04 (FP16) |

**Goal:** linear layers on CUDA use cuBLAS(Lt) with FP16 inputs and FP32 accumulation.
**Steps:**
- Implement the CUDA GEMM op with `cublasGemmEx` (or Lt), with compute type FP32.
- Handle row-major vs column-major and the weight transpose once, in one place.
- Grid-test it against the CPU GEMM over the shapes of Qwen3-0.6B and Qwen2.5-1.5B.
- `bench/gpu_gemv` times one M=1 GEMM and writes GB/s as JSON.
**Done when:** `ctest -L gpu -R gemm` passes on the T4, and `results/v0.4/REF-T/gemv.json` holds the M=1 GB/s.
**Learn first:** a GEMM at batch 1 is really a GEMV and is memory-bound; arithmetic intensity. Quiz: (1) How many bytes are moved and how many FLOPs are done for a 1x1536 by 1536x8960 FP16 GEMM? (2) Why use FP32 accumulation?

### ULIE-210: Embedding, residual add and fused SiLU-mul kernels
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | M | 208 | FR-G05, FR-E04 |

**Goal:** our own FP16 kernels for the simplest layers, written to the `gpu_compat.h` rules.
**Steps:**
- Embedding gather and residual add, with `half2` vector access.
- Fused SiLU-mul (the SwiGLU activation).
- Grid tests for each kernel.
**Done when:** `ctest -L gpu -R "embed|residual|silu"` passes on the T4.
**Learn first:** coalesced loads and vectorised `half2` access. Quiz: (1) Why does a fused SiLU-mul save memory traffic?

### ULIE-211: RMSNorm, QK-norm and the GPU lint script
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | M | 202, 208 | FR-G05, AR-07 |

**Goal:** RMSNorm and QK-norm with an FP32 block reduction, plus a lint script for all kernels.
**Steps:**
- RMSNorm and QK-norm, taken from the S2 source, with the reduction in FP32.
- Grid tests over hidden sizes and head dims.
- `scripts/lint_gpu.sh`: the S2 grep rules (no `asm(`, no literal warp size), run in CPU CI.
**Done when:** `ctest -L gpu -R "rmsnorm|qknorm"` passes on the T4, and `scripts/lint_gpu.sh` exits 0 in CI.
**Learn first:** block reductions with shared memory and warp shuffles. Quiz: (1) Why is RMSNorm memory-bound? (2) What does a block reduction do with shared memory?

### ULIE-212: RoPE kernel
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | M | 208 | FR-G05 |

**Goal:** a RoPE kernel for the `default` layout that Qwen3 and Qwen2.5 use. The other variants stay as registry entries.
**Steps:**
- Implement neox-style rotation on Q and K in FP16, with angles in FP32.
- Precompute the cos/sin table on the device at load.
- Grid-test against the CPU at positions 0, 1, 4095 and max context.
- `linear`, `llama3`, `yarn` and partial rotary fail at load with a clear error until M4.
**Done when:** `ctest -L gpu -R rope` passes on the T4, including the max-position case, and a unit test checks the load-time error for `yarn`.
**Learn first:** rotary position embedding, and why the angles must be computed in FP32. Quiz: (1) What breaks if `pos * inv_freq` is computed in FP16 at position 30,000? (2) What is the difference between the interleaved and neox layouts? Note: `docs/research/landscape/techniques/attention-variants.md`.

### ULIE-213: Prefill attention, part 1: KV write and simple causal GQA
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | M | 208 | FR-G07 |

**Goal:** a correct (not fast) causal prefill attention kernel with GQA, writing KV to a contiguous cache.
**Steps:**
- Write the prompt's K and V into a contiguous per-request cache.
- A simple kernel: one block per (query head, query row), full softmax in FP32. GQA maps several query heads to one KV head.
- Grid tests at lengths 1, 7, 128 and 512, head dims 64 and 128.
**Done when:** `ctest -L gpu -R attn_prefill_simple` passes on the T4.
**Learn first:** causal masking and GQA. Quiz: (1) What does GQA save? (2) Why does the naive N x N score matrix not fit at N=4096?

### ULIE-214: Prefill attention, part 2: tiled online softmax
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | M | 213 | FR-G07, FR-E04 |

**Goal:** a tiled prefill kernel with online softmax that works up to 4096 tokens.
**Steps:**
- Tile Q and K/V through shared memory. Keep the running max and sum in FP32.
- Keep the part 1 kernel as a second reference in tests.
- Grid tests at lengths 1, 7, 128, 512 and 4096, head dims 64 and 128.
**Done when:** `ctest -L gpu -R attn_prefill` passes on the T4 at all lengths, and the tiled kernel matches the simple one within the written tolerance.
**Learn first:** online softmax and tiling. Quiz: (1) How does online softmax rescale the old sums? Note: `docs/research/landscape/techniques/flash-attention.md` and `attention-variants.md`.

### ULIE-215: Decode attention (GQA)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | M | 214 | FR-G07, FR-E04 |

**Goal:** a decode attention kernel for one new token over the contiguous cache.
**Steps:**
- Append the new K and V at the current position.
- Split the sequence across thread blocks and combine the partial softmaxes.
- Grid-test against the CPU at contexts from 1 to 8192.
- Write down why M3 replaces this kernel with paged decode.
**Done when:** `ctest -L gpu -R attn_decode` passes on the T4.
**Learn first:** why decode is memory-bound (it reads the whole KV cache for every token). Quiz: (1) How many KV bytes are read per token for Qwen2.5-1.5B at 4k context? (2) Why split the sequence for long contexts? Note: `docs/research/landscape/techniques/paged-attention.md`.

### ULIE-216: GPU sampler, part 1: filters on the device
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | M | 208 | FR-G06, FR-D04 (GPU) |

**Goal:** sampling filters run on the device in the documented order, and only token ids come back.
**Steps:**
- Greedy (argmax), temperature, top-k, top-p and min-p, in the FR-D03 order from M1.
- Copy back only the ids (and logprobs, when asked for).
- Test the masks against the CPU sampler on fixed logits.
**Done when:** `ctest -L gpu -R sampler_filters` passes on the T4: greedy matches the CPU exactly, and each filter's mask matches the CPU on fixed logits.
**Learn first:** top-p by sorting vs by threshold search. Quiz: (1) Why apply the filters in one fixed order?

### ULIE-217: GPU sampler, part 2: seeded RNG and the determinism note
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | M | 216 | FR-G06, FR-D05 |

**Goal:** seeded sampling repeats, each request has its own RNG stream, and the GPU determinism limit is written down.
**Steps:**
- A per-request seeded Philox RNG, so other requests do not change the result.
- A distribution test over 10k draws against the expected probabilities.
- Write `docs/gpu-determinism.md` (FR-D05): logits may change with batch size, so tests use logprob closeness.
**Done when:** `ctest -L gpu -R sampler_rng` passes on the T4 (same seed gives the same ids; the chi-square test passes), and the doc page exists.
**Learn first:** counter-based RNGs. Quiz: (1) Why can a GPU result differ across batch sizes? (2) Why does each request get its own RNG stream?

### ULIE-218: Penalties in the GPU sampler (Should)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | S | 217 | FR-D09 (Should), FR-G06 |

**Goal:** presence, frequency and repetition penalties work on the device.
**Steps:**
- Keep per-request token counts on the device.
- Apply the additive and multiplicative penalties before temperature.
- Compare with HF `LogitsProcessor` outputs.
**Done when:** `ctest -L gpu -R penalties` matches the HF logits within tolerance.
**Learn first:** additive vs CTRL-style multiplicative penalties. Quiz: (1) What does repetition_penalty do to a negative logit?

### ULIE-219: Weight loading with mmap and pinned staging
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | M | 204, 206 | FR-M35, NFR-P26 (Should) |

**Goal:** weights go from mmap to the GPU through a pinned buffer with async copies.
**Steps:**
- A pinned staging ring (two buffers) and async copies on a load stream.
- Read the next file chunk while the current one is copying.
- Log the load time and GB/s.
- Test that a checksum of the device weights matches the host.
**Done when:** Qwen2.5-1.5B loads on the T4, `ctest -L gpu -R load` passes, and the load time is in `results/v0.4/REF-T/load.json`. Should: under 10 s with a warm page cache.
**Learn first:** pageable vs pinned memory, and PCIe bandwidth. Quiz: (1) Why is a copy from pageable memory slower? (2) What load time do you expect for 3.1 GB at 12 GB/s?

### ULIE-220: Qwen3-0.6B on the T4, part 1: ops wiring and correctness
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | M | 209-217, 219 | BC-21, BC-05, NFR-R16, FR-M71, TB-11 |

**Goal:** `ulie generate --device cuda:0` on Qwen3-0.6B in FP16 gives the same greedy text as Hugging Face.
**Steps:**
- Register the CUDA ops in the ops registry, fixed at load. An unsupported op, dtype and device combination fails at load (NFR-R16).
- Add a build option and a run-time setting that exclude library entries (BC-05). cuBLAS is the only library entry in M2, and it keeps an own fallback entry.
- Run the M1 correctness suite on the T4 with the TB-11 rule: HF token in ULIE's top-5 logprobs and vice versa, and at least 99% greedy match at batch 1.
**Done when:** on Kaggle, the correctness suite passes for Qwen3-0.6B FP16 under TB-11. An unsupported-op registration test fails at load. A build with library entries off passes the same suite.
**Learn first:** why selection is fixed at load. Quiz: (1) Why must an unsupported op fail at load and never mid-request?

### ULIE-221: Qwen3-0.6B on the T4, part 2: one sync per step and warm-up
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | M | 220 | FR-E03, FR-E05 |

**Goal:** a decode step does one device-to-host copy, and the engine warms up before it says ready.
**Steps:**
- Build the step inputs on the device. The only device-to-host copy per step is the sampled ids (and logprobs when asked).
- Run a worst-case warm-up forward before the `ready` log line, and record the workspace it measured.
**Done when:** an Nsight Systems trace on Kaggle shows one device-to-host copy per decode step, and a start-up log test shows warm-up done before `ready`.
**Learn first:** host-device sync, and why it kills decode speed. Quiz: (1) What does one extra `cudaMemcpy` per layer cost over 28 layers? (2) Why warm up before ready?

### ULIE-222: T4 roofline probes and memory sampler
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.2 | S | 209 | NFR-P04 (T4), TB-24 (GPU) |

**Goal:** measured T4 bandwidth and GEMM peak, so comparisons use a measured roofline.
**Steps:**
- `bench/gpu_probe`: a device copy-bandwidth probe and an FP16 cuBLAS GEMM peak probe.
- A memory sampler that reads NVML every 100 ms during runs and records peak memory.
**Done when:** `bench/gpu_probe` on Kaggle writes `results/v0.4/REF-T/probe.json`, and `tools/check_results.py` accepts the folder.
**Learn first:** why the measured bandwidth is lower than the spec. Quiz: (1) Why use the measured copy bandwidth for the roofline and not the 320 GB/s on the spec sheet?

### ULIE-223: HIP compile-only CI job
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.3 | M | 202, 209, 211 | NFR-SC30 (compile), BC-22, AR-07, UC-21 (HIP build), DP-02 (ROCm), NFR-M15 (Should) |

**Goal:** every push compiles all GPU kernels with `hipcc` for gfx942 and runs the grep rules.
**Steps:**
- Add a `rocm-compile` CMake preset and a GitHub Actions job in the ROCm dev container, pinned by digest.
- Map cuBLAS calls to hipBLAS through `gpu_compat.h`.
- Grep checks: no `asm(`, no literal warp size, and vendor headers only under `src/backends/` and `src/kernels/`.
- Build the ROCTx marker path (Should).
**Done when:** the `rocm-compile` CI job is green on a push, a test branch with `asm("...")` in a kernel turns it red, and the preset-list test includes `rocm-compile`.
**Learn first:** what compile-only CI proves and what it does not. Quiz: (1) Name a bug that compile-only CI cannot catch. (2) Why pin the container by digest?

### ULIE-224: Qwen2.5 (QKV bias) on CPU and T4
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.4 | M | 221 | FR-M02, AR-15, UC-20, TB-11 |

**Goal:** Qwen2.5 runs through the registry, with changes only in `src/models/`.
**Steps:**
- A registry entry with the QKV bias flag and the weight-name map.
- Add the bias in the GEMM epilogue or in a separate kernel, with a grid test.
- Golden tests on Qwen2.5-0.5B (CPU) and Qwen2.5-1.5B-Instruct (T4, FP16).
- A CI check that the change set adding the family touches only `src/models/`, tests and docs.
**Done when:** the golden tests pass on CPU, and on the T4 under the TB-11 rule (at least 99% greedy match), and the path check passes on the Qwen2.5 PR.
**Learn first:** how the registry separates the layer layout from the model family. Quiz: (1) Which parts differ between the Qwen2.5 and Qwen3 blocks?

### ULIE-225: Dtype resolution and the BF16-on-T4 refusal
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.4 | M | 221 | FR-M72 (refusal), BC-16 (T4), NFR-R14, BC-15, FR-E04, UC-08 |

**Goal:** a BF16 model on the T4 is refused unless the user asks for FP16.
**Steps:**
- Resolve `--dtype auto|fp16|bf16|fp32` per device, from `DeviceCaps`.
- A BF16 checkpoint on sm_75 is refused with a message that names `--dtype fp16` and `--allow-fallback`.
- With the flag: cast at load and log a `warn`. `--allow-fallback` never splits a model and never acts after load (BC-15).
**Done when:** integration test on the T4: a BF16 model exits non-zero without the flag, and with the flag it runs in FP16 and logs the `warn`. A test confirms a sticky error with the flag set still exits.
**Learn first:** the range and precision of FP16 vs BF16. Quiz: (1) What is the largest FP16 value? (2) Why can a model trained in BF16 overflow in FP16?

### ULIE-226: Fallback table rows and effective dtype everywhere
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.4 | M | 225 | BC-14, NFR-R15, FR-M39, NFR-LG18 (fallback), BC-11 (Should) |

**Goal:** every M2 row of the fallback table has a test, and the effective dtype is shown wherever the user looks.
**Steps:**
- One test per M2 row of the table in PRD section 6.6: rows 1-4, 6 and 8-11, with fake caps. Rows 5 and 7 come in M4 and M3.
- Show the effective backend, device and dtype in the `model_loaded` line, in `ulie info` and in `/v1/models` metadata.
- `ulie info --model` shows the op → implementation table (Should).
**Done when:** `ctest -R fallback_table` passes all M2 rows, and a log-schema test checks the effective-dtype fields.
**Learn first:** why a silent fallback is worse than a refusal. Quiz: (1) What would a user conclude from a benchmark run that silently fell back to FP32?

### ULIE-227: FP16-safe list and model compatibility table
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.4 | M | 224, 226 | FR-M43, FR-M42, BC-25 (T4), BC-17, FR-M71 |

**Goal:** each model run in FP16 on the T4 is checked for overflow, and a generated table says what has been tested.
**Steps:**
- `scripts/fp16_safe.sh`: an overflow probe that scans activations and logits for NaN and Inf over the golden prompts.
- Run it for Qwen3-0.6B and Qwen2.5-1.5B on the T4. Treat the FP16 run of a BF16 checkpoint as its own config in the correctness suite (BC-17).
- `tools/compat_table.py` builds the model table (model x precision x device, tested or untested, commit and date) and the T4 rows of `docs/support-matrix.md` from `results/`.
**Done when:** `scripts/fp16_safe.sh` runs on Kaggle, both models are marked "FP16-safe" or "not FP16-safe" with evidence, the Qwen2.5-1.5B FP16 correctness run is committed, and `tools/compat_table.py` regenerates the table with no diff.
**Learn first:** where FP16 overflow happens (the residual stream, large activations). Quiz: (1) Why check activations and not only the logits?

### ULIE-228: Reasoning markers in the registry
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.4 | S | M1 registry (ULIE-122) | FR-M11 |

**Goal:** the registry names each model's think markers so the API can split out the reasoning text.
**Steps:**
- Add `think_start` and `think_end` to the registry entry (Qwen3: `<think>`, `</think>`).
- Expose them through the model info that the server reads.
- Unit tests for Qwen3, and for "none" on Qwen2.5.
**Done when:** `ctest -R registry_think` passes.
**Learn first:** how reasoning models format their output. Quiz: (1) Why keep the markers in the registry and not in the API code?

### ULIE-229: `HttpServer` interface and route table
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.5 | M | M1 closed | FR-A01, FR-A04, FR-A12, FR-A32, NFR-SC16, NFR-SC17, NFR-R18 |

**Goal:** HTTP sits behind ULIE's own interface, and every route names its auth class.
**Steps:**
- A `HttpServer` interface, with the cpp-httplib implementation in one file under `src/server/`.
- A route table: path, method and auth class (public for `/health` and `/ready` only, API key, or admin). A test fails any route with no class.
- 404 and 405 return the OpenAI JSON error envelope, not HTML.
- Thread-pool size and max connections are explicit settings, shown in the start-up log and `ulie info`.
**Done when:** `ctest -R http_routes` passes, `curl -s localhost:PORT/nope` returns the JSON envelope with a 404, and an include check finds no cpp-httplib types outside `src/server/`.
**Learn first:** HTTP/1.1 keep-alive and thread-per-connection servers. Quiz: (1) Why hide cpp-httplib behind an interface? (2) What does each open connection cost? Note: `docs/research/landscape/engines/vllm.md` (API server).

### ULIE-230: `EngineChannel`, part 1: messages and the engine thread
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.5 | M | 229 | AR-11, FR-A04 |

**Goal:** HTTP threads and the engine thread talk only through messages: submit, stream and stats.
**Steps:**
- Versioned request and response message types.
- A multi-producer queue into the engine thread, and a per-request output queue back.
- The engine loop runs one request at a time (M2 has no batching).
**Done when:** `ctest -R engine_channel` passes with a fake engine: 100 submits all complete in order of arrival.
**Learn first:** message passing vs shared state, and why the engine owns one thread. Quiz: (1) What race appears if HTTP threads read engine state directly? Note: `docs/research/landscape/techniques/continuous-batching.md` (what M3 adds on top).

### ULIE-231: `EngineChannel`, part 2: cancel, ThreadSanitizer and the include check
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.5 | M | 230 | NFR-R23, AR-11 |

**Goal:** cancel works through the channel, and there is no shared mutable state.
**Steps:**
- A `cancel` message. The engine drops the request and frees its cache at the next step.
- A ThreadSanitizer test with many concurrent submits and cancels.
- An include check: `src/server/` never includes engine internals.
**Done when:** `ctest -R engine_channel` passes under ThreadSanitizer, and the include check passes in CI.
**Learn first:** data races and what TSan finds. Quiz: (1) Why can a cancel arrive after the request already finished?

### ULIE-232: `ulie serve`, `/health`, `/ready` and `/v1/models`
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.5 | M | 230 | FR-A41, FR-A08, FR-A09, FR-A10, NFR-M09, NFR-M10, NFR-LG21, NFR-SC07 |

**Goal:** `ulie serve` loads one model on one device, warms up, and then marks itself ready.
**Steps:**
- Flags `--model`, `--served-model-name`, `--host`, `--port` and `--device`, plus the other FR-A41 flags that M2 supports.
- `/health` returns 200 from the start and does no GPU work. `/ready` returns 200 only after load and warm-up, else 503 with the state name. The `ready` line is written then.
- `/v1/models` returns exactly one entry plus the `ulie` extension object. A request with another `model` gets a 404.
- SIGTERM writes a `shutdown` line with the reason.
**Done when:** `pytest tests/api/test_serve_start.py` passes on CPU: `/ready` is 503 during load and then 200, `/v1/models` matches the schema, a wrong model name gets 404, and SIGTERM during load writes the `shutdown` line.
**Learn first:** liveness vs readiness probes. Quiz: (1) Why must `/health` do no GPU work? Note: `docs/research/landscape/engines/triton-inference-server.md`.

### ULIE-233: Request validation: schema, deny list and content parts
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.5 | M | 229 | FR-A15, FR-A16, FR-A18, FR-A19, AR-12, NFR-S21 |

**Goal:** every field is type-checked and range-checked before it reaches the engine.
**Steps:**
- A schema check per route. Errors return 400 `invalid_parameter` with `param` set.
- Deny-listed fields (`chat_template` and others) always get 400. Other unknown fields are ignored.
- Content parts: text parts are joined. Image, audio and file parts get 400 `unsupported_content`.
- No `assert` or unchecked index on any input-derived value.
**Done when:** `pytest tests/api/test_validation.py` passes, with one negative test per field rule.
**Learn first:** why there is no `assert` on input-derived values. Quiz: (1) Why reject `chat_template` but ignore other unknown fields?

### ULIE-234: Limits as config keys
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.5 | M | 233 | FR-A36, NFR-S19, NFR-SC12, NFR-SC14, NFR-LG13 (Should) |

**Goal:** every request limit is a config key with a printed value, and each one is enforced.
**Steps:**
- Add each NFR-S19 limit to the key table: body size, prompt tokens, `max_tokens`, `n`, `top_logprobs` (≤ 20), stop strings and stop ids.
- Max context is the smallest of the config limit, `--max-model-len` and the pool size. Prompt plus output must fit.
- Body size over the limit gets 413. Show every limit in the start-up log and in `--print-config`.
- Log unknown fields at `debug` by name only (Should).
**Done when:** `pytest tests/api/test_limits.py` has one negative test per limit and they all pass, and the config test over the key table passes.
**Learn first:** why cpp-httplib's 100 MB default body limit is a risk. Quiz: (1) Why is max context the smallest of three values?

### ULIE-235: Chat templates, part 1: Jinja engine and HF-matching render
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.5 | M | 233 | FR-M60, FR-M61 |

**Goal:** chat prompts are rendered from the model's own template, exactly as HF renders them.
**Steps:**
- Pick llama.cpp `common/jinja` or minja after a licence and fit check. Record the choice in `docs/decisions.md`.
- Render with `add_generation_prompt`.
- Render tests against HF `apply_chat_template` output for fixed message sets.
**Done when:** render tests match HF output byte for byte for Qwen3 and Qwen2.5.
**Learn first:** what a chat template does. Quiz: (1) Why must the render match HF byte for byte?

### ULIE-236: Chat templates, part 2: kwargs allow-list and template refusal
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.5 | S | 235 | FR-A17, NFR-S07, NFR-S08, FR-M62 (Should) |

**Goal:** `enable_thinking` works per request, and request-supplied templates are refused.
**Steps:**
- Pass only allow-listed `chat_template_kwargs` keys (`enable_thinking`).
- A template sent in a request is refused, unless the operator turns on the config key (off by default).
- A model with no template still serves `/v1/completions`. Chat gives a clear 4xx (Should).
**Done when:** render tests match HF for Qwen3 with thinking on and off, and `pytest tests/api/test_templates.py` checks the refusal and the allow-list.
**Learn first:** template injection. Quiz: (1) What could a hostile template do inside the renderer?

### ULIE-237: Completions and chat, non-streaming
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.5 | M | 232, 235 | FR-A05, FR-A06, FR-A07, FR-D08 |

**Goal:** `/v1/completions` and `/v1/chat/completions` return full answers on CPU.
**Steps:**
- Map the request fields to the engine's sampling parameters.
- `prompt` can be a string or a token-id array. Several prompts in one request get 400.
- Support `ignore_eos` and `min_tokens`, and return a `usage` block.
- Document the ULIE extensions in one table.
**Done when:** `pytest tests/api/test_nonstream.py` passes with golden responses on Qwen3-0.6B (CPU).
**Learn first:** the OpenAI request and response shapes, and finish reasons. Quiz: (1) When is `finish_reason` `length`, and when is it `stop`?

### ULIE-238: Streaming detokenizer with UTF-8 and stop-string hold-back
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.5 | M | 237 | FR-M54, TB-15 |

**Goal:** streamed text pieces never contain broken UTF-8 or a partial stop string.
**Steps:**
- A streaming detokenizer that holds back split UTF-8 bytes until the character is complete.
- Join it with the M1 stop handling (ULIE-125): hold back stop-string prefixes, and never emit the stop text.
- Unit tests with emoji, CJK and stop strings that span 2 and 3 tokens.
**Done when:** `ctest -R stream_detok` passes: joined pieces equal the non-streamed text byte for byte, and no stop text appears.
**Learn first:** multi-byte UTF-8 characters and BPE byte tokens. Quiz: (1) Why can one emoji span two tokens? (2) Why hold back a stop-string prefix?

### ULIE-239: SSE streaming for chat and completions
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.5 | M | 238 | FR-A20, FR-A21, UC-02, TB-15 |

**Goal:** streamed output is byte-compatible SSE, flushed per token.
**Steps:**
- The first chunk carries `role`, the last carries `finish_reason`, a `usage` chunk comes when asked for, then `[DONE]`.
- Flush each chunk at once, and send the headers early.
- Tests that the joined deltas equal the non-streamed text, and the right `finish_reason` for EOS, `max_tokens` and stop strings.
**Done when:** `pytest tests/api/test_stream.py` passes, and `curl -N` shows tokens arriving one at a time.
**Learn first:** the SSE format. Quiz: (1) Why send the headers before the first token is ready?

### ULIE-240: Reasoning split into `reasoning_content`
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.5 | S | 228, 239 | FR-A25 (Qwen3), UC-23 |

**Goal:** text inside `<think>` goes to `reasoning_content`, streaming and not.
**Steps:**
- Split on the registry markers, including markers split across tokens.
- Do the same in SSE deltas.
**Done when:** `pytest tests/api/test_reasoning.py` passes on Qwen3-0.6B (CPU), streaming and not.
**Learn first:** how a split marker is detected. Quiz: (1) What happens if `</think>` never comes?

### ULIE-241: Logprobs in chat and legacy formats
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.5 | M | 239 | FR-D10, FR-A22, UC-03 (generate-until) |

**Goal:** logprobs work in the chat and legacy completion formats and match HF.
**Steps:**
- Chat `logprobs` and `top_logprobs`. Legacy `logprobs: k` with `tokens`, `token_logprobs`, `top_logprobs` and `text_offset`. Cap k at 20.
- Document that logprobs come from the raw log-softmax, before penalties and temperature.
**Done when:** `pytest tests/api/test_logprobs.py` passes on Qwen3-0.6B (CPU), and the logprobs match HF within tolerance on the golden prompts.
**Learn first:** log-softmax, and whether logprobs are taken before or after the sampling filters. Quiz: (1) What does lm-eval need logprobs for?

### ULIE-242: Bind address and API keys
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.6 | M | 229 | NFR-S12, NFR-S13, NFR-S14, NFR-S15, FR-A34, FR-A35, NFR-S24 (API keys), NFR-LG16 (API keys) |

**Goal:** ULIE listens on localhost by default and checks Bearer keys that come from env or a file.
**Steps:**
- The default bind is `127.0.0.1`. ULIE warns when it binds wider.
- API keys come from env or a key file and are compared in constant time. When keys are set, every route except `/health` and `/ready` needs one, including `/metrics`.
- An admin key guards control routes. They return 403 if no admin key is set. A user key never opens an admin route.
- Keys passed as plain flags or plain YAML values are refused. With no keys, all routes are open and a `warn` is logged.
**Done when:** `pytest tests/api/test_auth.py` passes: 401, 403, refusal of `--api-key abc`, and a canary-key grep finds no key in any body or log.
**Learn first:** timing attacks on string comparison. Quiz: (1) Why is `==` on keys unsafe?

### ULIE-243: Connection limits and disconnect cancel
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.6 | M | 231, 239 | NFR-S20, FR-A37, NFR-R09, UC-06 (disconnect) |

**Goal:** slow or vanished clients cannot hold up the engine, and a disconnect frees the request within one step.
**Steps:**
- Header, body, idle and slow-client timeouts, a per-request wall-time limit, and max connections and max streams.
- On a disconnect or a failed socket write, send `cancel` through `EngineChannel`.
- The engine frees the request's cache within one step and counts the event.
**Done when:** `pytest tests/api/test_disconnect.py` passes: when the client is killed mid-stream, cache bytes return to the baseline within one step. A slow-client test is cut off at the timeout.
**Learn first:** how a server detects a closed socket. Quiz: (1) Why might a disconnect be noticed only on the next write?

### ULIE-244: Fuzz targets for request JSON and templates
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.6 | M | 233, 236 | NFR-S04 (request JSON, templates), NFR-S21, NFR-S07, AR-12 |

**Goal:** libFuzzer targets on the request parser and the template renderer run in CI.
**Steps:**
- A fuzz target for request JSON → internal request (sampling params).
- A fuzz target for template rendering with fuzzed messages.
- A seed corpus taken from the API tests. Add both to the ClusterFuzzLite setup from ULIE-116b (short run per PR, long run on a schedule).
**Done when:** the `fuzz` CI job runs both targets for 60 s each with no crash under ASan and UBSan.
**Learn first:** coverage-guided fuzzing. Quiz: (1) Why keep a seed corpus?

### ULIE-245: Request ids and the finish line
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.7 | M | 237 | NFR-LG08, NFR-LG09, NFR-LG10, NFR-LG11, NFR-LG12, NFR-LG14, NFR-LG23, FR-A29, UC-13 (logs), NFR-LG15 (Should) |

**Goal:** each request writes exactly one finish line, with timestamps and no prompt text.
**Steps:**
- `request_id` is the same value as `X-Request-Id` and the response `id`.
- Context fields on every line: request, model, backend, device, worker.
- One `request_finished` line with the raw timestamps and the derived ms values. A failed request logs its cause once at `error`.
- Prompt text is off by default. `--log-prompts` turns it on, with a cut length and a start-up `warn` (Should).
**Done when:** `pytest tests/api/test_logs.py` passes: the schema check holds, a canary prompt at `trace` level is found nowhere, and a 1,000-request run gives one line per good request and at most two per failed one.
**Learn first:** the definitions of TTFT, TPOT, ITL and E2E. Quiz: (1) Why log the raw timestamps and not only the derived ms?

### ULIE-246: Error mapping and the `openai` SDK suite (CPU)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.5 | M | 239, 240, 241, 242 | FR-A02, FR-A30, FR-A31, FR-A33, NFR-R20, TB-16, G-08 |

**Goal:** the pinned `openai` SDK works against ULIE, and every error maps to the matching SDK exception class.
**Steps:**
- Pin the `openai` package in CI.
- Tests for chat and completions, streaming and not, with the usage chunk. Raw-HTTP tests for cases the SDK hides.
- One test per error row → SDK exception class. Messages name the field and the limit, and never echo prompt text or keys.
- A docs warning: the SDK retries 429 and 5xx twice, and the server never retries.
**Done when:** `pytest tests/sdk/` is green in CPU CI against the tiny model, with at least one test per endpoint and per error code.
**Learn first:** how the SDK parses errors and retries. Quiz: (1) Why can one prompt be generated twice?

### ULIE-247: Prometheus `/metrics` with vLLM-compatible names
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.7 | M | 204, 232, 242, 245 | NFR-M01, NFR-M03, NFR-M04, NFR-M05, NFR-M06, NFR-M08, FR-M39, NFR-S13 (`/metrics`), G-10, UC-13 (metrics) |

**Goal:** `/metrics` serves the listed metrics with exact names and units, and low-cardinality labels.
**Steps:**
- Counters and histograms from the M1 registry: TTFT, TPOT, ITL, E2E and queue time.
- A device memory gauge from `memory_stats()`, and `ulie_engine_info` with the effective backend, device and dtype.
- No summaries, and no request ids, user content, keys or paths in labels. `/metrics` needs a key when keys are set.
**Done when:** `curl /metrics | promtool check metrics` passes, a test confirms the names match the NFR list, and a test gets 401 on `/metrics` without a key when keys are set.
**Learn first:** histograms vs summaries, and label cardinality. Quiz: (1) Why compute percentiles in PromQL? Note: `docs/research/landscape/engines/vllm.md` (metric names).

### ULIE-248: NVTX ranges
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.7 | S | 221 | NFR-M13, UC-18 (Nsight) |

**Goal:** engine phases show up as named ranges in Nsight Systems.
**Steps:**
- A `ULIE_RANGE`/`ULIE_MARK` macro that compiles to NVTX v3, ROCTx or a no-op, and can be compiled out.
- Ranges around `schedule`, `prepare_inputs`, `prefill`, `decode`, `sample` and `detokenize`.
- Capture one trace on Kaggle.
**Done when:** `nsys profile ulie generate ...` on the T4 shows all six ranges, and the `.nsys-rep` file plus a screenshot are in `results/v0.6/`.
**Learn first:** reading an Nsight timeline. Quiz: (1) What gap pattern shows a CPU-bound step?

### ULIE-249: Fault-injection flags and OOM per request
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.8 | M | 205, 239 | NFR-R38 (first flags), NFR-R02 |

**Goal:** debug builds can inject faults, and an OOM fails only the affected request.
**Steps:**
- Debug-only flags: `alloc_fail`, `illegal_address`, `nan`, `hang`, `slow_client`. A release binary rejects them.
- With `alloc_fail`, the affected request ends with a 500 or an SSE `error` event, and the next request succeeds.
**Done when:** `pytest tests/fault/test_flags.py` passes on CPU (a release build rejects each flag) and `pytest tests/fault/test_oom.py` passes on the T4.
**Learn first:** why fault flags must never ship in release builds. Quiz: (1) What could a user do with `hang` in production?

### ULIE-250: Sticky device errors fail fast
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.8 | M | 206, 221, 249 | NFR-R04, NFR-R06, NFR-R19, G-05 |

**Goal:** a sticky device error fails fast with a clear message, and no stream hangs.
**Steps:**
- On a sticky error: `/ready` returns 503, in-flight requests end with a 500 or an SSE `error` event, one log line is written, and the process exits non-zero.
- A watchdog on the step so `hang` ends the same way.
**Done when:** `pytest tests/fault/test_sticky.py` passes on the T4 for `illegal_address` and `hang`: the stream ends with an SSE `error` event and the exit code is non-zero.
**Learn first:** failing fast vs trying to recover on GPUs. Quiz: (1) Why not reset the context and carry on?

### ULIE-251: NaN guard per request and the `compute-sanitizer` run
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.8 | M | 250 | NFR-R07, NFR-LG12, NFR-R36 |

**Goal:** NaN logits fail only one request, and the GPU tests are clean under `compute-sanitizer`.
**Steps:**
- A device-side NaN/Inf check on the logits, flagged per request.
- Fail that request (500 or SSE `error`) and log the cause once.
- M2 has no batching, so test with 4 queued requests where only one gets `nan`. The batch-of-4 form of the test comes in M3.
- Run the GPU test set under `compute-sanitizer` (memcheck and `--leak-check full`) on Kaggle.
**Done when:** the `nan` test passes (1 of 4 requests fails, 3 succeed), and `scripts/kaggle_run.sh --sanitize` reports 0 errors, with its log committed.
**Learn first:** where NaN comes from (FP16 overflow, divide by zero). Quiz: (1) Why check on the device and not on the host?

### ULIE-252: `ulie serve` on the T4: SDK suite and one model per device
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.5 | M | 224, 227, 246, 247 | FR-A02 (T4 run), UC-02, NFR-SC01, G-08 |

**Goal:** the milestone goal: the `openai` SDK streams a chat answer from `ulie serve` on a Kaggle T4.
**Steps:**
- Run `ulie serve` with Qwen2.5-1.5B-Instruct FP16 on a Kaggle T4.
- Run `pytest tests/sdk/` against it.
- On a Kaggle 2× T4 session, serve with `--device cuda:0` and check that `nvidia-smi` shows no ULIE memory on GPU 1.
**Done when:** `pytest tests/sdk/` is green on the T4, the `nvidia-smi` output from the 2× T4 check is committed, and the README states the one-model-one-device limit.
**Learn first:** nothing new. Quiz: (1) Why does the T4 run catch bugs that CPU CI does not?

### ULIE-253: `--fake-model` and the client accuracy check
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.9 | M | 239 | NFR-P06 |

**Goal:** the benchmark client is proven accurate before any comparison.
**Steps:**
- `ulie serve --fake-model` streams tokens at a fixed rate with a fixed TTFT.
- Pin `vllm bench serve` and run it against the fake model.
- Check that the client measures the fake rate and TTFT within 5%.
**Done when:** `bench/check_client.sh` passes on the laptop, and its result file is committed under `results/v0.6/`.
**Learn first:** client-side vs server-side timing. Quiz: (1) Why test the client against a known rate? Note: `docs/research/landscape/engines/vllm.md`.

### ULIE-254: `bench/run.py`, the lock file and the accuracy gate
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.9 | M | 253, 133a | TB-21, TB-22, TB-30, TB-06, NFR-P05 |

**Goal:** one command runs a benchmark for any engine under the protocol.
**Steps:**
- `bench/run.py <config>` starts the engine (ULIE, vLLM or `llama-server`), runs the warm-up, runs 3 measured repetitions, and writes raw CSV/JSON and `environment.json` into `results/<version>/`.
- A lock file per round with the exact versions of the client, AIPerf and every engine and its flags. It is committed before the first measured run.
- `bench/run.py` refuses to write a result unless the correctness pass marker exists for the same commit and config.
**Done when:** `bench/run.py configs/ref-c-ulie.yaml` runs on the laptop and `tools/check_results.py` accepts the output, and a test with a missing pass marker exits with an error.
**Learn first:** why the lock file comes before the results. Quiz: (1) What can go wrong if the vLLM version changes between two runs?

### ULIE-255: First fair comparison on REF-C (CPU)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.9 | M | 246, 254 | NFR-P05, NFR-P15 (a) |

**Goal:** single-user numbers for ULIE and `llama-server` on the laptop, with the same settings.
**Steps:**
- Same model (Qwen3-0.6B), precision, prompts, output length, template and pinned client for both engines.
- Run `bench/run.py` for each engine.
- Report ULIE as % of `llama-server` at batch 1 against the ≥ 70% target. Misses are included.
**Done when:** `results/v0.6/REF-C/compare.md` is committed with the raw files, and `tools/check_results.py` accepts the folder.
**Learn first:** why the same template and output length matter. Quiz: (1) Why does `ignore_eos` matter for a fair run?

### ULIE-256: First fair comparison on REF-T (T4) with the roofline %
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.9 | M | 222, 252, 254 | NFR-P05, NFR-P07 (reported), NFR-P09, NFR-P15 (a), TB-26, G-04, NFR-P10 (Should) |

**Goal:** single-user numbers for ULIE, vLLM and llama.cpp on the T4, with decode as % of the measured roofline.
**Steps:**
- Qwen2.5-1.5B FP16 on REF-T: ULIE vs vLLM and llama.cpp, 128 in / 512 out, batch 1, prefix cache off.
- Report decode as % of the measured roofline (from ULIE-222), p50 TPOT against ≤ ~17 ms, and p50 TTFT against ≤ 150 ms (Should). Misses are included.
- `bench/charts.py` makes every chart from the raw files only.
- If the pinned vLLM cannot run on sm_75, record that and compare with llama.cpp only.
**Done when:** `results/v0.6/REF-T/compare.md` is committed with the raw files and the roofline %, and `bench/charts.py` rebuilds the charts from a clean checkout with no diff.
**Learn first:** the bandwidth roofline for decode. Quiz: (1) What is the max tokens/s for 3.1 GB of weights at 300 GB/s? Note: `docs/research/landscape/engines/vllm.md` and `llama-cpp.md`.

### ULIE-257: Cold start, load time and the regression baseline
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.9 | M | 219, 256 | NFR-P27 (binary), NFR-P29, TB-25, NFR-P26 (Should) |

**Goal:** the cold-start breakdown is measured, and a regression baseline exists.
**Steps:**
- `bench/coldstart.py` times each stage: process start → weights loaded → KV allocated → warm-up done → `/ready` → first token, and records the page-cache state.
- Do runs with a warm and a cold page cache.
- Store the baseline. `scripts/regress.sh` fails on a throughput loss over 5% or a p50 TTFT or TPOT rise over 5%.
**Done when:** `results/v0.6/REF-T/coldstart.json` and the baseline are committed, `scripts/regress.sh` passes against itself, and it fails against a fake result 10% slower.
**Learn first:** page-cache effects. Quiz: (1) Why report cold and warm runs separately?

### ULIE-258: M2 close: toolchain re-check, release gate and write-up
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E2.9 | M | all above | NFR-SC34, NFR-SC27, NFR-SC30, TB-29, NFR-SC35 (Should) |

**Goal:** all M2 exit checks pass, and the owner signs off the write-up.
**Steps:**
- Re-check the CUDA, ROCm, driver and Kaggle image facts (Should).
- Release-gate checklist (TB-29): CPU CI, CUDA 12/13 builds, GPU suite on the T4, HIP job, sanitizer and fuzz jobs, and the regression check, each with a link.
- Walk through the 11 exit criteria with links to the evidence.
- Write-up: problems hit, what did not work, and the numbers.
**Done when:** every row of the M2 exit table and the TB-29 checklist links to a green job or a committed result, and the owner signs off.
**Learn first:** nothing new. Quiz: (1) Which M2 result surprised you most, and why?

## 6. M3: Serving core, the MVP (v0.7-v0.10)
**Goal:** 32 concurrent users on an L4 from the CUDA Docker image, with a published report against vLLM and llama.cpp ([mvp.md](mvp.md)). Since 2026-11-26 the MVP also includes **parallel sampling (`n` > 1) with copy-on-write KV blocks** (322a-322d), the PagedAttention paper's sharing feature.
**Hardware:** laptop CPU for 301-313, then the Kaggle T4 from 314. Rentals: 319b (REF-D, BF16) and 335b + 336 (one REF-L session). **Cost:** ~$35-60.
**Gates:**
- Spike S3 must pass and its result note (`docs/spikes/s3-*.md`) must exist before ULIE-301. Today only the code in `spikes/s3-paged-scheduler/` exists.
- ULIE-318 needs the S1 result. `docs/spikes/s1-flashinfer-t4.md` says "GPU run not yet done".
- Fault flags (`hang`, `illegal_address`) come from M2 ULIE-249. They exist only in debug and test builds (NFR-R38).
**Size:** 65 tickets (10 L, 49 M, 6 S): about 72 days.

| Version | Tickets | Hardware |
|---|---|---|
| v0.7 Paged KV pool and scheduler on CPU | 301-313 | Laptop CPU |
| v0.8 Paged attention on GPU, BF16 | 314-319b | Kaggle T4; rented RTX 3090/4090 (REF-D) |
| v0.9 Prefix cache, parallel sampling, admission, lifecycle | 320-328 | Laptop CPU; Kaggle T4 |
| v0.10 Docker, release, report = MVP | 329-336d | Kaggle T4; RunPod; rented L4 (REF-L) |

### ULIE-301: Block pool with free list and ref counts
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.1 | M | S3 result note | FR-K02, FR-K05, NFR-M07 |

**Goal:** a `BlockPool` in `src/cache/` that hands out fixed-size KV block ids, counts refs and never loses a block.
**Steps:**
- Port `BlockManager` from `spikes/s3-paged-scheduler/engine.py` to C++ (pool, free list, ref counts). Keep it host-only: it tracks ids, not memory.
- Add `allocate()`, `incref(id)` and `decref(id)`. A block goes back to the free list only when its ref count is 0.
- Add `check_invariant()`: free + used + cached = total. Debug builds call it after every change.
- GoogleTest cases: double free, a ref count going below zero, and one block shared by two requests.
**Done when:** `ctest -R cache_block_pool` passes under ASan and UBSan. The invariant test runs 10,000 random allocate/incref/decref operations with no failure.
**Learn first:** why fixed-size blocks beat one contiguous cache per request (internal vs external fragmentation). Quiz: (1) What is wasted with a contiguous max-length cache? (2) Why can two requests share a block? (3) When may a block go back to the free list? Note: `techniques/paged-attention.md`.

### ULIE-302: Block tables, CSR page table and per-layer cache spec
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.1 | M | ULIE-301 | FR-K02, FR-K09, FR-K10 |

**Goal:** each request gets an append-only block table, and all tables of a step pack into one CSR int32 page table that CPU and GPU kernels both read.
**Steps:**
- `BlockTable` per request: an append-only list of block ids, plus the number of tokens in the last block.
- `build_csr(requests)` returns `indptr`, `indices` and `last_page_len` (int32), in the same layout as FlashInfer.
- `CacheKind` enum (PagedKV, SlidingKV, Latent, State). Only PagedKV is built; the others fail with a clear error.
- Golden test: three requests with known lengths give a hand-written CSR.
**Done when:** `ctest -R cache_block_table` passes, including the hand-written CSR case and the "other cache kinds refuse" case.
**Learn first:** CSR (compressed sparse row) as a way to pack lists of different lengths. Quiz: (1) What does `indptr[i+1] - indptr[i]` mean? (2) Why do we need `last_page_len`? (3) Why use the same layout as FlashInfer? Notes: `techniques/paged-attention.md`, `techniques/flashinfer.md`.

### ULIE-303: Memory estimator and start-up estimate print
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.1 | M | ULIE-302 | NFR-SC09, NFR-P23, FR-M25 |

**Goal:** before the model loads, ULIE computes and prints the memory estimate from the model config.
**Steps:**
- `MemoryEstimator` computes weight bytes, KV bytes per token (from **local** head counts, layers and dtype), and block size → blocks and tokens.
- Print the estimate before the weights load, and export it as metrics.
- `--dry-run` prints the estimate and exits.
**Done when:** `ctest -R cache_estimator` matches Worked example 1 in `docs/nfr.md` within ±5%. `ulie serve --model <qwen3-0.6b> --dry-run` prints weights, KV bytes per token, block size, blocks and tokens, and exits 0.
**Learn first:** the KV size formula (2 × layers × kv_heads × head_dim × bytes, per token). Quiz: (1) How many KV bytes per token does Qwen3-0.6B need in FP32? (2) Why use local head counts and not global ones? Note: `techniques/paged-attention.md`.

### ULIE-303b: Profiled workspace, device arena and pool sizing
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.1 | M | ULIE-303 | FR-K01, FR-K04, AR-09, NFR-SC08, NFR-SC10 |

**Goal:** at start-up, ULIE measures the worst-case workspace with a profiled forward pass, then makes the KV pool and the workspace in one allocation each.
**Steps:**
- Do a profile run at `--max-num-batched-tokens` to measure the workspace. Then size the pool with the FR-K04 formula.
- Make one KV allocation and one workspace arena through `Device` (CPU backend first).
- Max concurrent sequences = min(`--max-num-seqs`, what the pool can hold with the watermark).
**Done when:** `ctest -R cache_pool_sizing` passes. It checks that the `Device` allocator is called exactly twice at start-up (KV and workspace), that the block count equals the formula, and that `--max-num-seqs` is clamped to pool capacity.
**Learn first:** why measure the workspace instead of guessing. Quiz: (1) What happens if the workspace is under-estimated? (2) What breaks if we allocate on the per-token path? Notes: `techniques/paged-attention.md`, `engines/vllm.md`.

### ULIE-304: Fake model runner and trace replayer in C++
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.2 | M | ULIE-301 | FR-S13, TB-17 |

**Goal:** a runner with no model, a step-time model and a trace replayer, so every scheduler test runs in CPU CI in seconds.
**Steps:**
- `FakeRunner` returns scripted tokens. Step time = fixed cost + per-token cost (the `TimedFakeRunner` values from the S3 spike).
- Trace format: JSON lines with arrival time, prompt length, max tokens and cancel time. Add a replayer with a virtual clock.
- The S3 spike has no trace files. It makes requests with `make_requests` and `tight_pool`. Use them to write two checked-in traces: mixed, and memory pressure.
**Done when:** `ctest -R engine_trace_replay` replays both traces the same way twice with the same seed, in under 5 s.
**Learn first:** why test a scheduler without a model (speed, repeatable results, virtual time). Quiz: (1) What does a virtual clock give us that wall time cannot? (2) Which scheduler bugs can a fake runner not find? Note: `techniques/continuous-batching.md`.

### ULIE-305: StepPlan, Executor and persistent batch
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.2 | M | ULIE-304 | FR-E01, FR-E02, AR-18 |

**Goal:** the scheduler hands a plain-data, serialisable `StepPlan` to an `Executor`. The executor runs one flat token batch with per-sequence lengths and returns the sampled tokens.
**Steps:**
- `StepPlan` struct, per request id: token count, positions and its slice of the CSR page table. Add serialise and deserialise.
- `Executor` interface. `FakeExecutor` wraps `FakeRunner`; `LocalExecutor` is a stub for the real model.
- Persistent batch: a fixed state row per request, updated in place and not rebuilt each step.
- Unit test: a plan with two prefill chunks and three decodes makes one flat batch with the right offsets.
**Done when:** `ctest -R engine_step_plan` passes, including a test that every plan from the mixed trace survives serialisation unchanged. A counting allocator shows no heap allocation inside `Executor::run` on the fake path.
**Learn first:** why prefill and decode can share one forward pass (attention is per sequence; GEMMs are per token). Quiz: (1) What is in a persistent batch row? (2) Why must `StepPlan` be plain data that can be serialised (hint: worker mode in M5)? Note: `techniques/continuous-batching.md`.

### ULIE-306: Token-budget scheduler with continuous batching
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.2 | L | ULIE-305 | FR-S01, FR-S02, FR-S03, FR-S11, FR-S12, AR-08, NFR-SC11, UC-04 |

**Goal:** a scheduler that plans again every step under one token budget. It serves decodes first, caps one request's prefill, and talks to the KV pool only through the narrow interface.
**Steps:**
- KV interface: `can_allocate`, `allocate_slots(req, n)`, `free(req)`, `prefix_hit(req)`. For now the `prefix_hit` stub returns 0.
- Each step: running decodes first, then waiting prefills until the budget or the long-prefill cap is reached.
- Expose the waiting count and waiting prompt tokens, for admission later.
- Debug-build thread-owner assert: only the engine thread may touch scheduler or KV state.
**Done when:** `ctest -R engine_scheduler` passes. No plan goes over the budget, a new request joins at the next step, and a finished one leaves at once. The thread-owner assert fires in a test that calls from another thread.
**Learn first:** static vs continuous batching, and the token budget. Quiz: (1) Why serve decodes before new prefills? (2) What goes wrong without a prefill cap? (3) Why one owner thread and no locks? Notes: `techniques/continuous-batching.md`, `engines/vllm.md`.

### ULIE-307: Chunked prefill
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.2 | M | ULIE-306 | FR-S04, NFR-SC11 |

**Goal:** a prompt longer than the remaining budget or the cap is split over several steps, and a chunk can start after cached blocks.
**Steps:**
- Track `num_computed_tokens` per request and plan the next chunk from it.
- Chunk edges do not need to match block edges. Test both cases.
- Add a hook for a non-zero start offset. The prefix cache uses it in ULIE-321.
**Done when:** `ctest -R engine_chunked_prefill` passes. With no other requests, budget 512 and a cap of at least 512, a 4,096-token prompt takes 8 steps, and the fake runner sees every position exactly once.
**Learn first:** Sarathi-style chunked prefill and why it protects running streams. Quiz: (1) What does chunking cost (extra KV reads)? (2) Why does the last chunk produce the first token? Note: `techniques/continuous-batching.md`.

### ULIE-308: Policy interface, FCFS and no starvation
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.2 | M | ULIE-306 | FR-S07, FR-S08 |

**Goal:** the waiting order and the victim choice are a swappable `Policy`. FCFS is the default, and nothing starves below capacity.
**Steps:**
- `Policy` interface (waiting order and victim choice), `FcfsPolicy`, and a reverse-order test policy.
- Fairness test with the fake runner: below capacity, the longest queue wait stays bounded.
**Done when:** `ctest -R "engine_policy|engine_fairness"` passes: the reverse policy changes the plans, and the max queue wait in the steady below-capacity trace stays under the bound written in the test.
**Learn first:** starvation and FCFS. Quiz: (1) What is starvation? (2) How does FCFS bound it? Note: `techniques/continuous-batching.md`.

### ULIE-308b: Recompute preemption and no-evict mode
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.2 | L | ULIE-308 | FR-S05, FR-S06, NFR-R03 |

**Goal:** when blocks run out, the GPU path preempts the newest request by recompute. The CPU path admits only what fits.
**Steps:**
- Recompute preemption: the policy's victim (newest by default) loses all its blocks and goes back to the waiting queue. Tokens already sent are kept.
- No-evict mode, the default on CPU: admit a request only if blocks for `prompt + max_tokens` can be reserved.
- A test-only switch that forces recompute mode on CPU, so ULIE-312 can test preemption without a GPU.
**Done when:** `ctest -R engine_preemption` passes the memory-pressure trace in both modes with no crash, and the invariant holds after every step. In no-evict mode no request is ever preempted.
**Learn first:** recompute vs swap preemption. Quiz: (1) Why pick the newest request as the victim? (2) Why is recompute bad on CPU? Notes: `techniques/paged-attention.md`, `engines/vllm.md`.

### ULIE-309: Cancellation and k-token step seam
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.2 | M | ULIE-308b | FR-S09, FR-S10, NFR-R09 |

**Goal:** `abort(id)` is safe in every state, and a running request can take k > 1 tokens per step and roll back the rejected ones.
**Steps:**
- `abort(id)` takes effect at the next step boundary in all four states: waiting, mid chunked prefill, mid decode and preempted.
- `allocate_slots(req, k)` and `rollback(req, r)`, which frees whole blocks that are no longer used.
- A fake-runner option that "rejects" some of the k tokens, to test rollback.
**Done when:** `ctest -R engine_cancel` passes for all four states, with block accounting back to baseline within one step. The k=4 rollback test keeps the invariant.
**Learn first:** what speculative decoding needs from a scheduler (check k tokens, keep some). Quiz: (1) Why do cancels take effect only at a step boundary? (2) What must rollback free? Note: `techniques/speculative-decoding.md`.

### ULIE-310: Fuzzed trace replay and zero-allocation decode check
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.2 | M | ULIE-309 | NFR-M07, AR-09, NFR-SC08, FR-S13, TB-17 |

**Goal:** prove M3 exit criteria 1 and 2 on CPU: block accounting holds under fuzzed traces, and decode does no device allocation.
**Steps:**
- Trace fuzzer: random arrivals, lengths, cancels and k values. Print the seed when a run fails.
- Check the invariant after every step. Add a libFuzzer target for the replayer.
- Counting `Device` allocator: assert zero calls during a decode run.
- Add a short run to CPU CI and a long run to the nightly job.
**Done when:** `ctest -R engine_fuzz_trace` runs 1,000 seeded traces with zero invariant failures. `fuzz_trace_replay -runs=100000` finds no crash. The allocator-count test reads 0 during decode.
**Learn first:** property-based testing and invariants. Quiz: (1) Why print the seed? (2) State the invariant in one line. No landscape note.

### ULIE-311: CPU paged attention and KV writes on the real model
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.2 | L | ULIE-303b, ULIE-310 | FR-K02, FR-E01, AR-09 |

**Goal:** `LocalExecutor` runs the M1 CPU forward pass over the paged KV pool and gives the same greedy output as HF.
**Steps:**
- CPU reference paged attention: reads KV through the CSR page table, plain loops, FP32.
- Write KV into blocks at the slot positions from the plan.
- Fill in the `LocalExecutor` stub from ULIE-305.
**Done when:** with paging on, `ctest -R golden_qwen3_cpu` gives greedy output equal to HF, and `ctest -R golden_tiny_random_paged` passes in CPU CI.
**Learn first:** how attention reads K and V through a block table (look up by block id + offset). Quiz: (1) With block size 16, where does token 37 of a request live? (2) Why keep a plain CPU reference? Note: `techniques/paged-attention.md`.

### ULIE-311b: Engine loop behind `ulie serve` on CPU
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.2 | M | ULIE-311 | FR-E01, FR-E02, AR-08, AR-18 |

**Goal:** `ulie serve` on CPU goes through the new scheduler on one engine thread, and both executors pass one scheduler suite.
**Steps:**
- Replace the M2 one-at-a-time loop with the engine loop on one engine thread. Requests come in through `EngineChannel` (from M2 ULIE-230).
- Run the scheduler suite with the tiny-random model through `LocalExecutor`, as well as through `FakeExecutor`.
- Keep the M2 `openai` SDK tests green.
**Done when:** `ctest -R engine_scheduler_local` (the same suite run on `LocalExecutor`) passes. The M2 `openai` SDK suite passes against `ulie serve` on CPU.
**Learn first:** message passing into a single-owner thread. Quiz: (1) What crosses `EngineChannel`, and what never does? (2) Why must both executors pass the same suite? No landscape note.

### ULIE-311c: M3 engine and KV metrics
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.8 | M | ULIE-311b | NFR-M03, NFR-M04, NFR-M07 |

**Goal:** the M3 rows of the metric list exist with the right names, types and labels.
**Steps:**
- Add queue, prefill and decode time histograms, running and waiting gauges, preemptions, `ulie_kv_cache_usage_ratio`, `ulie_kv_cache_blocks{state}`, step seconds, batch size, scheduled tokens per step, rejections by reason, and the `ulie_engine_last_step_timestamp_seconds` heartbeat.
- Prefix-cache counters are only declared here. ULIE-321 increments them.
- Update the checked-in metric-name golden list.
**Done when:** `ctest -R "metrics_golden_list|metrics_kv_blocks"` passes. The scraped name/type/label set equals the list, and `free + used + cached` from `/metrics` equals total after the mixed trace.
**Learn first:** counters vs gauges vs histograms. Quiz: (1) Why is `ulie_kv_cache_blocks` a gauge with a `state` label and not three metrics? No landscape note.

### ULIE-312: Features do not change results (CPU A/B)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.2 | M | ULIE-311b | FR-E07, FR-S04, FR-S05, NFR-SC13, TB-13 |

**Goal:** turning batching, paging, chunked prefill and preemption on or off gives token-identical greedy output on CPU FP32.
**Steps:**
- Test matrix over a mixed trace, on the tiny-random model and on Qwen3-0.6B (short prompts).
- Force preemption with a tiny pool and the ULIE-308b test switch. Force chunking with a tiny budget.
- Return 400 before queueing for a request that can never fit (`prompt + max_tokens` over the context or the pool).
**Done when:** `ctest -R ab_features_cpu` passes every cell of the matrix with exact token equality. The never-fits test returns 400.
**Learn first:** why FP32 on CPU must match exactly but GPU only needs close logprobs (reduction order). Quiz: (1) Which feature changes reduction order? (2) Why does a never-fit request get 400, not 503? No landscape note.

### ULIE-313: Block size benchmark and KV waste on CPU (v0.7 close)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.1 | M | ULIE-312 | FR-K03, NFR-P22, NFR-P23 |

**Goal:** measure KV waste and capacity at block sizes 16, 32 and 64 on the mixed workload, choose the default, then write up v0.7.
**Steps:**
- Sample waste (allocated slots minus used tokens) on the fake-runner mixed trace. Report the median and the peak.
- Compare the capacity reported at start-up with the formula.
- Write `results/v0.7/` with `environment.json`. Draft the v0.7 write-up, including what did not work.
**Done when:** `ulie bench kv-waste --block-size 16,32,64` writes a table to `results/v0.7/`, and `tools/check_results.py results/v0.7` passes. Waste is < 5% at block size 16, and capacity is within ±5% of the formula.
**Learn first:** internal fragmentation for each block size. Quiz: (1) What waste do you expect at block size 64 with 300-token requests? (2) Why did vLLM move its default to 64? Notes: `techniques/paged-attention.md`, `engines/vllm.md`.

### ULIE-314: GPU KV arena and KV write kernel on CUDA
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.3 | M | ULIE-313 | FR-K01, FR-K02, AR-09 |

**Goal:** the KV pool and workspace live on the GPU, and a kernel writes new K and V into their block slots.
**Steps:**
- CUDA `Device` arena: one KV allocation and one workspace at start-up, sized by a profiled forward pass on the T4.
- `kv_write` kernel (FP16) that scatters K and V by slot mapping, with a CPU-twin test in the kernel grid harness.
- Allocation counter on the CUDA backend. The decode check runs in ULIE-318b, when a GPU paged decode exists.
**Done when:** on Kaggle T4, `ctest -L gpu -R "kernel_kv_write|cuda_arena_startup"` passes: the grid passes, and the arena test sees exactly two device allocations at start-up.
**Learn first:** slot mapping (block id × block size + offset) and coalesced writes. Quiz: (1) Why one big allocation instead of one per block? (2) What is a slot mapping? Note: `techniques/paged-attention.md`.

### ULIE-315: Attention op interface and shared paged grid
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.3 | M | ULIE-314 | FR-G08, FR-K09 |

**Goal:** `attention_prefill(PagedArgs)` and `attention_decode(PagedArgs)` as ops, with one test grid that every implementation must pass.
**Steps:**
- `PagedArgs`: Q, KV pool, CSR page table, GQA group size, scale and causal flag.
- Register the CPU reference from ULIE-311 as the oracle.
- Grid: batch 1-64, context 1-4,096, block size 16/32/64, the GQA ratios of both models, and mixed lengths.
**Done when:** `ctest -R attn_grid_cpu` passes on CPU. The grid is a parameterised test that a GPU kernel can join by registering one line.
**Learn first:** GQA (many query heads share one KV head). Quiz: (1) How many query heads per KV head does Qwen2.5-1.5B have? (2) Why must our kernels and library kernels read the same tables? Notes: `techniques/attention-variants.md`, `techniques/flashinfer.md`.

### ULIE-316: Own paged decode attention kernel
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.3 | L | ULIE-315 | FR-G09 |

**Goal:** a CUDA C++ paged decode kernel (GQA, FP16/BF16 KV) that passes the shared grid and also compiles for HIP.
**Steps:**
- One thread block per (sequence, KV head). Loop over pages, with online softmax in FP32.
- Load all query heads of a GQA group, so KV is read only once.
- Compile it in the HIP compile-only CI job (from S2).
**Done when:** on Kaggle T4, `ctest -L gpu -R attn_grid_cuda_decode` passes 100% (FP16 KV). The HIP compile-only CI job is green. The BF16 KV cases run on REF-D in ULIE-319b.
**Learn first:** why decode attention is memory-bound, and online softmax. Quiz: (1) Why accumulate in FP32? (2) What does online softmax avoid? Notes: `techniques/paged-attention.md`, `techniques/flash-attention.md`.

### ULIE-316b: Decode attention bandwidth benchmark
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.3 | S | ULIE-316 | NFR-P08 |

**Goal:** measure our decode kernel as % of the T4's memory bandwidth.
**Steps:**
- Bandwidth = bytes of KV read ÷ time, as % of the measured T4 copy bandwidth.
- Batch 1, 16 and 64, at 1k context.
**Done when:** `ulie bench attn-decode` writes `results/v0.8/attn-decode-t4/` with % of bandwidth at batch 1, 16 and 64, and `tools/check_results.py results/v0.8/attn-decode-t4` passes.
**Learn first:** arithmetic intensity. Quiz: (1) What is the arithmetic intensity of decode attention per KV byte? Note: `techniques/paged-attention.md`.

### ULIE-317: Own simple paged prefill attention over chunks
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.3 | L | ULIE-315 | FR-G10, FR-S04 |

**Goal:** a simple, correct paged prefill kernel that handles chunks starting after cached blocks. It is the fallback on every GPU.
**Steps:**
- Causal mask with a start offset, for a chunk that follows earlier chunks or cached blocks.
- Simple tiling. Correctness comes first; speed is M4's FlashAttention-style work.
- Join the shared grid and add chunk-offset cases.
**Done when:** on Kaggle T4, `ctest -L gpu -R attn_grid_cuda_prefill` passes 100%, including offset chunks.
**Learn first:** prefill is compute-bound; causal mask with an offset. Quiz: (1) Why is prefill compute-bound and decode memory-bound? (2) Which keys may query position p see when the chunk starts at s? Notes: `techniques/flash-attention.md`, `techniques/continuous-batching.md`.

### ULIE-317b: Prefill MFU report
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.3 | S | ULIE-317 | NFR-P11 |

**Goal:** report prefill MFU for our prefill kernel at 512 and 4,096 tokens.
**Steps:**
- FLOPs from the attention shape; MFU = achieved ÷ T4 FP16 peak.
**Done when:** `ulie bench attn-prefill` writes MFU at 512 and 4,096 tokens to `results/v0.8/attn-prefill-t4/`, and `tools/check_results.py` passes on it.
**Learn first:** MFU. Quiz: (1) Why is MFU the right measure for prefill but not for decode? Note: `techniques/flash-attention.md`.

### ULIE-318: FlashInfer path (only if S1 passed)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.3 | M | ULIE-315, S1 result | FR-G11, FR-G08 |

**Goal:** register pinned FlashInfer prefill (the default on NVIDIA) and decode behind the same op interface, or write down why not.
**Steps:**
- If S1 failed: write the gap into the v0.8 write-up and close this ticket.
- Otherwise: add the FlashInfer headers at the version pinned in S1 (build time only, no Python at run time).
- Wrap the plan/run calls and reuse our CSR tables unchanged.
- Join the shared grid.
**Done when:** on Kaggle T4, `ctest -L gpu -R attn_grid_flashinfer` passes 100%, or the v0.8 write-up links the S1 failure note.
**Learn first:** FlashInfer's plan/run split and its page-table format. Quiz: (1) Why does FlashInfer need a "plan" step? (2) What does pinning a version protect against? Note: `techniques/flashinfer.md`.

### ULIE-318b: Paged GPU forward pass in `ulie serve` on the T4
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.3 | L | ULIE-316, ULIE-317 | FR-E01, FR-E07, FR-S05, AR-09, TB-13 |

**Goal:** the M2 CUDA forward pass runs over the paged KV pool through the new scheduler, with the same results as the unpaged path.
**Steps:**
- Wire `kv_write` and the attention ops into the CUDA `LocalExecutor`. Use FlashInfer prefill if ULIE-318 registered it, or our own kernel otherwise.
- GPU A/B matrix, as in ULIE-312: batching, chunking and recompute preemption (tiny pool) on and off, with close logprobs.
- Zero device allocation during decode, using the ULIE-314 counter.
**Done when:** on Kaggle T4, `ctest -L gpu -R "golden_qwen25_t4_paged|ab_features_cuda|alloc_count_cuda_decode"` passes. A chunked prompt gives the same greedy output as the unchunked run, and the allocator count reads 0 during decode.
**Learn first:** why GPU results match only to a tolerance. Quiz: (1) What tolerance do we use for logprobs, and why? Note: `techniques/paged-attention.md`.

### ULIE-319: Own-vs-library attention results on T4
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.3 | M | ULIE-316b, ULIE-317b, ULIE-318, ULIE-318b | FR-G21, NFR-P08, NFR-P11 |

**Goal:** publish our-kernel-vs-library attention numbers on the T4, with % of roofline.
**Steps:**
- `ulie bench attn` on T4: our decode and prefill vs FlashInfer (if present), and our sampler vs the FlashInfer sampler.
- Script every REF-D run for ULIE-319b and test it here first, so the rental time is spent only on measuring.
**Done when:** `results/v0.8/attn.md` gives % of roofline on every row, and `tools/check_results.py results/v0.8` passes. The REF-D script finishes cleanly on the T4 (with FP16).
**Learn first:** the roofline model. Quiz: (1) What is the peak bandwidth of a T4 vs an RTX 4090? (2) What counts as "bytes moved" for decode? Notes: `techniques/flashinfer.md`, `engines/vllm.md`.

### ULIE-319b: BF16 run on rented REF-D (v0.8 close)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.3 | M | ULIE-319 | FR-E04, FR-M72, FR-G09, FR-E07 |

**Goal:** run Qwen2.5-1.5B in BF16 on a rented RTX 3090/4090 (about 4-8 h), then write up v0.8.
**Steps:**
- Check BF16 greedy output against HF (close logprobs). Run the BF16 KV cases of the decode grid. Rerun the attention benchmarks.
- On T4, check that BF16 is still refused without `--dtype fp16`.
- Save `results/v0.8/ref-d/` and write up v0.8.
**Done when:** `ctest -R "golden_bf16|attn_grid_cuda_decode"` passed on REF-D, with the log committed under `results/v0.8/ref-d/`. `tools/check_results.py results/v0.8/ref-d` passes. The T4 refusal test passes.
**Learn first:** BF16 vs FP16. Quiz: (1) Why can BF16 not run on a T4? (2) Why does BF16 need less overflow care than FP16? Note: `engines/vllm.md`.

### ULIE-320: Prefix cache hash chain, tenant id and PrefixIndex
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.4 | M | ULIE-313 | FR-K06, FR-K07, NFR-S23 |

**Goal:** full blocks get a hash-chain key with a tenant salt, looked up through a `PrefixIndex` interface, with a token compare on every hit.
**Steps:**
- Put a tenant id in the request context: from the API key, or an optional ~256-bit salt.
- Key = hash(parent key, block tokens, extra keys). The tenant id is mixed into the first block.
- `PrefixIndex` interface, a `HashChainIndex`, and a stub index for interface tests.
- Compare tokens on every hit. A forced hash collision must count as a miss.
**Done when:** `ctest -R cache_prefix_index` passes: same tokens and same tenant hit, a different tenant misses, and a forced collision misses.
**Learn first:** hash chains vs radix trees. Quiz: (1) Why chain the parent key? (2) Why still compare tokens? (3) What does the tenant salt prevent? Notes: `techniques/prefix-caching.md`, `engines/vllm.md`.

### ULIE-321: Prefix cache in the scheduler, LRU eviction and A/B
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.4 | L | ULIE-320, ULIE-312, ULIE-311c | FR-K08, FR-K05, FR-E07, UC-05, TB-13 |

**Goal:** requests reuse cached prefix blocks, unused cached blocks are evicted LRU with the tail first, and output is identical with the cache on or off.
**Steps:**
- Wire up `prefix_hit(req)` in the KV interface. Chunked prefill starts after the hit, using the ULIE-307 hook.
- LRU over cached blocks with ref count 0. A finished request's blocks go to the LRU in reverse order.
- Increment the prefix-cache metrics from ULIE-311c. The block invariant now includes cached blocks.
**Done when:** `ctest -R "ab_prefix_cache|cache_lru_order"` passes on CPU: greedy output is identical with the cache on and off, the LRU order test passes, and `/metrics` shows a non-zero hit rate on the shared-prefix trace.
**Learn first:** why evict the tail of a prefix before its head. Quiz: (1) What happens to TTFT on a hit, and why? (2) Why free in reverse order? Note: `techniques/prefix-caching.md`.

### ULIE-321b: Shared-prefix TTFT on T4 and the single-tenant page
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.4 | S | ULIE-321, ULIE-318b | NFR-P18, NFR-S22, UC-05 |

**Goal:** show the TTFT gain from the prefix cache on the T4, and document the single-tenant limit.
**Steps:**
- `ulie bench shared-prefix` with a ~1,000-token system prompt, cache on and off.
- Doc page: v1 is single-tenant, and the prefix cache can leak prefixes through timing.
**Done when:** on Kaggle T4, `ulie bench shared-prefix` writes `results/v0.9/shared-prefix-t4/` (accepted by `tools/check_results.py`) and shows cached p50 TTFT ≤ 20% of uncached, with identical outputs. The doc page is linked from the security docs.
**Learn first:** timing side channels. Quiz: (1) How could one user learn another user's prompt from TTFT? Note: `techniques/prefix-caching.md`.

### ULIE-322a: Fork and copy-on-write in the block pool
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.1 | M | ULIE-321 | FR-K19, FR-K05, NFR-M07 |

**Goal:** a sequence can be forked so that parent and child share every KV block, and a write into a shared block first copies it. This is the PagedAttention rule that parallel sampling and beam search need. Added by the 2026-11-26 amendment (ADR-0016).
**Steps:**
- `fork(parent) -> child`: copy the block table and `incref` every block.
- Before a KV write, `ensure_writable(seq, block)`: if the ref count is above 1, take a new block, queue a copy (src, dst), `decref` the old block and point the table at the new one.
- Collect all queued copies of a step into one `CopyPlan` in the `StepPlan`. The executor runs them before the KV write. The CPU twin does the copy with `memcpy`.
- Extend `check_invariant()` and the ULIE-310 trace fuzzer with fork and write operations.

**Done when:** `ctest -R "cache_cow_fork|cache_cow_invariant"` passes under ASan. A fork followed by one write makes exactly one copy, the other sequence's KV bytes are unchanged, and 1,000 fuzzed fork/write/free traces keep the invariant.
**Learn first:** copy-on-write, as in `fork()` for processes. Quiz: (1) Which block must be copied when two forks of a 37-token prompt (block size 16) each add one token? (2) Why may only a ref-count-1 holder write? (3) Why batch all copies of a step into one launch? Note: `techniques/paged-attention.md` §3.5 and §8.

### ULIE-322b: Sequence groups in the scheduler (parallel sampling)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.2 | M | ULIE-322a, ULIE-308b, ULIE-309 | FR-S19, FR-D15, FR-S05, FR-S10 |

**Goal:** a request with `n` > 1 is one group: prefilled once, forked `n` ways, then scheduled, preempted and cancelled as a whole.
**Steps:**
- Add `SequenceGroup` to the scheduler. After the last prefill chunk, fork `n` - 1 children (ULIE-322a). Each child gets its own RNG stream from `seed + index`.
- The token budget counts one decode token per live sequence.
- Preemption picks a whole group as the victim and frees every block it holds. Abort frees the whole group.
- The group finishes when every sequence has finished. Each sequence keeps its own finish reason.

**Done when:** `ctest -R engine_seq_group` passes with the fake runner: one prefill for `n` = 4, then 4 decode rows per step; a tiny pool forces whole-group preemption and the group's outputs equal a run without pressure; abort mid-decode returns block accounting to baseline in one step.
**Learn first:** why a group must be preempted all-or-nothing. Quiz: (1) What goes wrong if only one child of a group is preempted? (2) Why does each child need its own RNG stream? Notes: `techniques/paged-attention.md` §3.5, `engines/vllm.md` §4.2.

### ULIE-322c: `n` > 1 in the API and batched prompt arrays
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.9 | M | ULIE-322b, ULIE-311b | FR-A26, FR-D15, NFR-S19 |

**Goal:** `n` > 1 works on chat and completions, streaming and not, and a `prompt` array on `/v1/completions` uses the same path. This is Must at M3 since the 2026-11-26 amendment.
**Steps:**
- Accept `n` up to `max-n` (default 8). Above it, return 400 naming the limit.
- Stream each choice with its `index`. The `usage` block counts prompt tokens once.
- Map a `prompt` array of k prompts to k groups that finish into one response.
- Add a `ulie_prefill_requests_total` check: `n` = 4 adds one prefill.

**Done when:** `pytest tests/api/test_n_choices.py` passes with the `openai` SDK on CPU: `n` = 4 gives 4 choices, each equal to a separate run with its seed; the metric shows one prefill; `n` = 9 gets 400; a 3-prompt array gives 3 choices.
**Learn first:** how OpenAI streams several choices. Quiz: (1) Why does `usage.prompt_tokens` not grow with `n`? No new landscape note; re-read `techniques/paged-attention.md` §3.5.

### ULIE-322d: Block-copy op on CUDA and `n` > 1 on the T4
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.3 | S | ULIE-322c, ULIE-318b | FR-K19, AR-03, FR-E07 |

**Goal:** the `CopyPlan` runs as one batched block-copy kernel on the GPU, tested against the CPU twin.
**Steps:**
- Write a `kv_block_copy` kernel (one launch for all pairs in a step) and add it to the kernel grid.
- Run the `n` = 4 API test on the T4.

**Done when:** on Kaggle T4, `ctest -L gpu -R "kernel_kv_block_copy|seq_group_cuda"` passes (grid bit-exact; each of 4 choices logprob-close to its own seeded run), and the allocator count during decode stays 0.
**Learn first:** batching many small copies into one launch. Quiz: (1) Why not call `cudaMemcpyAsync` once per block? Note: `techniques/paged-attention.md` §5.

### ULIE-323: Admission: bounded queue, 503 + Retry-After
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.5 | M | ULIE-311b | NFR-R10, NFR-R11, NFR-R21, FR-S12, UC-07 |

**Goal:** the wait queue is bounded by request count and by queued prompt tokens. Extra requests get a fast 503 `server_is_overloaded` with `Retry-After`.
**Steps:**
- Admission in `src/server/` reads the scheduler's queue state through `EngineChannel`.
- `Retry-After` is worked out from queue depth (at least 1 s).
- Load test above the limit with the fake engine. Compare admitted p99 TPOT with a run at exactly the limit.
- Check whether the `openai` SDK honours `Retry-After` (an open question in `docs/nfr.md`), and record the answer.
**Done when:** `pytest tests/load/test_overload.py` passes. Every extra request gets 503 + `Retry-After` within 1 s, and admitted p99 TPOT stays within 10% of the at-limit run.
**Learn first:** load shedding, and why fast rejection protects admitted users. Quiz: (1) Why bound by prompt tokens and not only by count? (2) 503 vs 429? Note: `engines/triton-inference-server.md`.

### ULIE-324: Per-request deadlines and timeout endings
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.5 | M | ULIE-309, ULIE-311b | NFR-R08, NFR-R22 |

**Goal:** total, queue and TTFT deadlines are checked every step. Expiry gives a 504, or a clean partial ending that the `openai` SDK can parse.
**Steps:**
- Add deadline fields to the request context. Check them at each step boundary and abort through `abort(id)`.
- Non-streaming before the first token → 504. Streaming after tokens were sent → the chosen `finish_reason` or an `error` event.
- SDK test for both endings.
**Done when:** `pytest tests/api/test_deadlines.py` passes: the 504 case works, the SDK parses the partial stream with no exception, and blocks are freed in the same step.
**Learn first:** why the engine must enforce deadlines, not only the client. Quiz: (1) Why not kill the request in the middle of a step? No landscape note.

### ULIE-325: SIGTERM drain and second-signal abort
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.5 | M | ULIE-323 | NFR-R30, NFR-R31, UC-14 |

**Goal:** on SIGTERM, `/ready` returns 503, new work is refused with `draining`, in-flight requests finish within `drain_timeout` (25 s default), and the process exits 0.
**Steps:**
- The signal handler only sets a flag (async-signal-safe). The main thread runs the drain.
- `/ready` returns 503, new requests get 503 `draining`, and in-flight requests carry on.
- A second signal aborts everything and exits.
**Done when:** `pytest tests/lifecycle/test_drain.py` passes under load: in-flight streams finish, a new request gets 503, and the exit code is 0. Its second-signal case shows the process exits within 1 s.
**Learn first:** async-signal safety. Quiz: (1) Why may a signal handler not call `printf`? (2) Why flip `/ready` before closing? Note: `engines/triton-inference-server.md`.

### ULIE-326: Watchdog heartbeat with soft and hard limits
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.5 | M | ULIE-311c | NFR-R33, NFR-R34 |

**Goal:** the engine updates a heartbeat every step. A watchdog thread logs state at the soft limit and treats a hang as a sticky error at the hard limit.
**Steps:**
- Set the `ulie_engine_last_step_timestamp_seconds` gauge (from ULIE-311c) every step.
- The watchdog checks only while work is pending. At the soft limit it logs the step, running requests and KV stats.
- At the hard limit (300 s default) it takes the same path as a sticky device error (exit non-zero).
- Test with the existing `hang` fault flag (NFR-R38, from M2 ULIE-249) and short limits.
**Done when:** `pytest tests/lifecycle/test_watchdog.py` passes. The soft-limit log line appears, the hard limit ends the process with the documented exit code, and an idle server does not trip it.
**Learn first:** why an idle engine must not trip the watchdog. Quiz: (1) What does a soft limit give you that a hard limit alone does not? No landscape note.

### ULIE-327: Failure-table map and checker
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.5 | M | ULIE-323, ULIE-324, ULIE-325, ULIE-326 | NFR-R39 |

**Goal:** a table in the test docs maps each row F-1 to F-13 → test → CI job, and a script checks it.
**Steps:**
- List the M1, M2 and M3 tests for each row in `docs/testing/failure-map.md`. GPU rows go to the T4 job; the rest go to CPU CI.
- Write `tools/check_failure_map.py`. It checks that each listed test id exists in `ctest -N` or in pytest collection, and lists the rows that have no test.
**Done when:** `pytest tools/tests/test_check_failure_map.py` passes (good map, missing row, unknown test id). `tools/check_failure_map.py --report` prints the gap list that ULIE-327b closes.
**Learn first:** fault injection. Quiz: (1) Which rows cannot run without a GPU, and why? No landscape note.

### ULIE-327b: Missing failure-row tests
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.5 | M | ULIE-327 | NFR-R39 |

**Goal:** every row F-1 to F-13 has at least one automated test.
**Steps:**
- Write the tests from the ULIE-327 gap list. F-2, F-3 under load, F-9 and F-11 are likely new.
- Add each one to the map.
**Done when:** `tools/check_failure_map.py` exits 0 in CPU CI, with a test id for each of F-1 to F-13.
**Learn first:** none beyond ULIE-327.

### ULIE-328: Parallel seams with world size 1 (v0.9 close)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.7 | M | ULIE-311b | FR-M25, AR-10, NFR-SC03 |

**Goal:** `ParallelConfig`, `NullCommunicator` and per-weight sharding rules exist and are used, with world size 1.
**Steps:**
- In `src/dist/`: `ParallelConfig`, `Communicator` and `NullCommunicator` (all-reduce does nothing).
- A sharding rule per weight (column, row or replicated) in the model entries. Layers use local head counts.
- Unit test with an all-ones config. Then write up v0.9.
**Done when:** `ctest -R dist_world1` passes, and `ctest -L golden` gives unchanged outputs.
**Learn first:** the Megatron column/row split. Quiz: (1) Which Llama weights are split by column and which by row? (2) Where does the all-reduce go? Note: `techniques/tensor-parallelism.md`.

### ULIE-329: Chat logprobs (Should)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.9 | M | ULIE-311b | FR-A24 |

**Goal:** chat `logprobs` with `top_logprobs`, streaming and not.
**Steps:**
- The chat logprobs object, streaming and not. The sampler already returns logprobs from M2.
**Done when:** `pytest tests/api/test_chat_logprobs.py` passes on CPU CI with the `openai` SDK.
**Learn first:** what a logprob is and how `top_logprobs` is picked. Quiz: (1) Why do the top-k probabilities not sum to 1? No landscape note.

### ULIE-329b: `/tokenize` (Could) and Node SDK tests (Should)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.9 | M | ULIE-311b | FR-A11, FR-A03 |

**Goal:** `/tokenize` + `/detokenize`, and Node SDK smoke tests in CI.
**Steps:**
- `/tokenize` and `/detokenize`, with the same auth and limits as the generation routes.
- Node SDK: one streaming and one non-streaming call per endpoint, in CI.
**Done when:** `pytest tests/api/test_tokenize.py` and `npm test --prefix tests/node-sdk` pass on CPU CI.
**Learn first:** chat templates. Quiz: (1) Why does `/tokenize` with `messages` give more tokens than the raw text? No landscape note.

### ULIE-330: Logging and metrics stay off the hot path
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.8 | M | ULIE-311c | NFR-M12, NFR-LG06, NFR-LG07, NFR-LG24 |

**Goal:** metrics cost < 1% of step time, and logging never blocks the loop (Should parts: LG06, LG07, LG24).
**Steps:**
- Async log writer with a bounded queue that drops and counts lines when full. Rate-limit repeated warn and error lines.
- Measure step time with metrics and logging on and off, on the fake engine and on the real CPU model.
**Done when:** `ulie bench overhead` shows metrics < 1% and `info` logging < 1% of step time. `ctest -R "obs_ratelimit|obs_log_queue_full"` passes.
**Learn first:** why the hot path must not lock or allocate. Quiz: (1) What happens to the decode loop if the log disk stalls? No landscape note.

### ULIE-330b: Metric and log schema docs, debug levels, step trace (Should/Could)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.8 | M | ULIE-330 | NFR-LG05, NFR-M21, NFR-LG25, NFR-LG27, NFR-LG28 |

**Goal:** the metric and log schemas are versioned docs, `debug`/`trace` work while serving, and an optional Perfetto step trace exists.
**Steps:**
- Write the metric list and log schema pages, with the deprecation rule.
- `trace` level: step lines ≤ ~200 bytes, counts only.
- Could: `--trace-file` Perfetto step trace with `trace.max_steps` and `trace.max_mb` caps.
**Done when:** `ctest -R "obs_trace_level|obs_trace_file_cap"` passes. The docs link check passes for the new pages.
**Learn first:** the Chrome trace format. Quiz: (1) Why cap the trace file? No landscape note.

### ULIE-331: CPU Docker image, non-root, no weights
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.6 | M | ULIE-325 | NFR-S30, UC-10 |

**Goal:** a multi-stage CPU image that runs as non-root, ships no weights, and passes the `/health` and `/ready` probes.
**Steps:**
- `deploy/docker/Dockerfile.cpu` on a runtime base. Non-root user, model from a mounted volume, and a `HEALTHCHECK`.
- Write `tools/check_image_no_weights.sh` (no `*.safetensors`, `*.gguf` or `*.bin` above a size limit in any layer).
**Done when:** in CI, the CPU image answers a chat request under `docker run`, `docker inspect` shows a non-root user, and `tools/check_image_no_weights.sh` passes.
**Learn first:** multi-stage builds, and why images carry no weights. Quiz: (1) Why non-root? (2) Liveness vs readiness? Note: `engines/triton-inference-server.md`.

### ULIE-331b: CUDA Docker image and cold-start breakdown
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.6 | M | ULIE-331, ULIE-318b | NFR-S30, NFR-P27, UC-10 |

**Goal:** a CUDA image that serves on the T4 or RunPod, with the cold start measured.
**Steps:**
- `deploy/docker/Dockerfile.cuda`. Use CUDA 12.x if the Kaggle driver needs it.
- Measure cold start (process → weights → KV → ready) and record it.
**Done when:** on Kaggle T4 or RunPod, the CUDA image answers a chat request, `tools/check_image_no_weights.sh` passes on it, and `results/v0.10/cold-start/` holds the breakdown (accepted by `tools/check_results.py`).
**Learn first:** the NVIDIA Container Toolkit. Quiz: (1) Why must the host driver be at least as new as the image's CUDA? Note: `engines/vllm.md`.

### ULIE-331c: Restart policy, systemd and K8s probe examples
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.6 | S | ULIE-331b | NFR-R24, UC-15 |

**Goal:** the repo ships the outside-restart examples that single-process mode relies on.
**Steps:**
- A compose file with `restart: unless-stopped`, a systemd unit example, and K8s probe examples (with a startup probe for slow loads).
**Done when:** CI runs `docker compose config`, `systemd-analyze verify` and `kubeconform` on the three examples, and all pass.
**Learn first:** startup vs liveness probes. Quiz: (1) Why does a slow model load need a startup probe? Note: `engines/triton-inference-server.md`.

### ULIE-331d: Image contract tests
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.6 | M | ULIE-331b, ULIE-325 | DP-25, DP-26, DP-27, DP-28, DP-29, DP-30, DP-31, DP-32, DP-37 |

**Goal:** both images follow every M3 image rule in PRD section 15, and a script proves it. Added at merge to close a coverage gap.
**Steps:**
- Multi-stage build on a runtime base pinned by digest. Add a CI check that every `FROM` has `@sha256:`.
- Entrypoint is `ulie serve`; every setting works as a `ULIE_*` env var. The image sets `ULIE_HOST=0.0.0.0`, and the no-API-key warning still fires.
- Run with the model mounted read-only, a read-only root filesystem and one writable temp dir.
- Use `--init` or a tiny init so SIGTERM reaches ULIE; document a `docker stop` timeout longer than `drain_timeout`.
- Build for `linux/amd64` (arm64 CPU image is Could, M5).
- Write `tests/image/check_image.sh <image>`: lists files (no `nvcc`, `gcc`, `python*`, `*.cpp`), checks the health status turns healthy, the effective-config line from env vars only, and the warning line. For the CUDA image, a run without `--gpus` must exit non-zero with a one-line message naming the flag.

**Done when:** `tests/image/check_image.sh` passes on the CPU image in CI and on the CUDA image on RunPod (log committed). `docker stop` under load cuts no request and exits 0.
**Learn first:** PID 1 and signals in containers. Quiz: (1) Why does a shell-form `ENTRYPOINT` break drain? (2) Why a read-only root filesystem? Note: `engines/triton-inference-server.md`.

### ULIE-332: Release archive without admin rights
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.6 | M | ULIE-331 | UC-11 |

**Goal:** a tar/zip that runs as a normal user, offline, with a local model.
**Steps:**
- Release archive job, tested as a normal user with networking off.
**Done when:** the CI release job is green: the archive runs `ulie serve` offline as a non-root user and answers one chat request.
**Learn first:** rpath and shipping shared libraries. Quiz: (1) Why must the archive not need `sudo`? No landscape note.

### ULIE-332b: Image SBOM and OSV scan
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.6 | M | ULIE-331b | NFR-S27, NFR-S28 |

**Goal:** the SBOM and the OSV scan cover the images, not only the source.
**Steps:**
- Extend `tools/make_sbom.py` (from M1) to the images: SPDX 2.3 + CycloneDX.
- OSV-Scanner on the images in CI.
**Done when:** the CI image job is green: both SBOM files exist for each image, and the OSV scan finds no high or critical issue.
**Learn first:** what an SBOM is, and why scan images and not only lockfiles. Quiz: (1) What does a base image bring that the lockfile does not show? No landscape note.

### ULIE-332c: TLS proxy example and SECURITY.md
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.6 | S | ULIE-331 | NFR-S16, NFR-S31 |

**Goal:** a tested nginx TLS example, `SECURITY.md` and a threat-model page (Should).
**Steps:**
- `deploy/nginx/` TLS example with a self-signed certificate test.
- Add `SECURITY.md` and the threat-model page.
**Done when:** in CI, `curl --cacert` through nginx returns a completion.
**Learn first:** TLS termination. Quiz: (1) Why terminate TLS at a proxy in v1? No landscape note.

### ULIE-332d: Archive contents and clean-machine tests
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.6 | M | ULIE-332, ULIE-332b | DP-06, DP-09, DP-10, DP-11, DP-12, DP-13, DP-18, DP-21 |

**Goal:** every archive is self-contained, ships only what it may, and runs on a clean machine and on an air-gapped host. Added at merge to close a coverage gap.
**Steps:**
- Release presets never use `-march=native`. Add a CI check of the compile flags.
- Linux uses `RPATH=$ORIGIN`; Windows puts DLLs beside `ulie.exe`. CPU variant libraries sit next to the binary (AVX2 baseline now; the AVX-512 variant joins at ULIE-432a).
- The CUDA archive is built for sm_75 to sm_90 plus PTX. The release notes state the minimum driver, and a start-up test with a mocked old driver checks it.
- Write `tools/release/check_archive.py`: `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES` and the SBOM exist and are not empty; bundled vendor files match an allow-list (cudart, cuBLAS, cuBLASLt only; no `nvcc`, no driver).
- Write the air-gapped walkthrough (archive or `docker save` tar plus the model folder) and run it once with networking off.

**Done when:** `tools/release/check_archive.py` passes on every M3 archive in CI; the clean-machine job (non-admin user, Linux and Windows runners) runs `ulie info` and one generate call; the air-gapped log is committed under `results/v0.10/airgap/`.
**Learn first:** `$ORIGIN` and how the loader finds libraries. Quiz: (1) Why is `LD_LIBRARY_PATH` a bad install step? (2) Why may we ship cudart but never `nvcc`? No landscape note; read `domains/deployment-and-environments.md` F6-F8.

### ULIE-332e: v0.10 release workflow, names, tags and changelog
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.6 | M | ULIE-331d, ULIE-332d | DP-08, DP-15, DP-36, DP-57, DP-60, DP-61 |

**Goal:** the MVP release is built by CI from a signed-off tag, with SemVer names, image tags and a changelog. ULIE-527a widens this workflow at M5. Added at merge to close a coverage gap.
**Steps:**
- Tag-triggered workflow: builds the archives and both images from the same commit; `ulie --version` shows the tag's commit.
- Archive names `ulie-<ver>-<os>-<arch>-<backend>` (tar.gz on Linux and macOS, zip on Windows). Image tags: exact version, minor line and `latest-*`. Docs use exact versions.
- Start `CHANGELOG.md` (Keep a Changelog) and write the deprecation-stage rule into `docs/releasing.md`.
- Owner actions before the first public push: make the repo public (DP-60), and record GHCR limits and the CUDA base-image terms in `docs/decisions.md` (DP-61). Until DP-61 is cleared, the CUDA image is built and tested but not pushed.

**Done when:** pushing `v0.10.0-rc.1` produces every archive and image; `tools/release/check_names.sh` passes on the output; the `--version` commit equals the tag commit; the DP-61 note is dated in `docs/decisions.md`.
**Learn first:** SemVer and release provenance. Quiz: (1) Why must archives and images come from the same commit? (2) Which change forces a MAJOR bump? No landscape note.

### ULIE-332f: Image smoke tests, install page and matrix rows
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.6 | M | ULIE-332e, ULIE-333 | DP-23, DP-33, DP-34, DP-58, DP-62, TB-20 |

**Goal:** each image is smoke-tested before release, the install page recipes are those same scripts, and the support matrix lists only rows with a passing run.
**Steps:**
- Smoke script per image: start, `/ready` 200, one `openai` SDK chat request, SIGTERM drain. CPU image in CI on every merge to main. CUDA image on a RunPod pod with `--gpus all` and with CDI (`--device nvidia.com/gpu=all`), log committed.
- Install page in the README: archive, CPU Docker, CUDA Docker and build from source. Each recipe is the script its smoke test runs.
- Update `docs/support-matrix.md` (ULIE-142, ULIE-227) with the M3 rows; rows with no passing run say "untested".

**Done when:** the CPU image smoke job is green; the CUDA smoke log (both GPU flags) is committed under `results/v0.10/release/`; `tools/check_support_matrix.py` passes; a docs check confirms each install recipe calls its smoke script.
**Learn first:** why docs must run as tests. Quiz: (1) What makes an install page go stale? No landscape note.

### ULIE-333: Crash-and-restart on T4
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.5 | M | ULIE-331c, ULIE-327b | NFR-R40, NFR-R24, UC-15 |

**Goal:** prove on real hardware that an out-of-bounds kernel ends the process and Docker brings it back to serving.
**Steps:**
- Build a **test** variant of the CUDA image. Release images reject fault flags (NFR-R38).
- Run the `illegal_address` fault (from M2 ULIE-249) on Kaggle T4 or RunPod with the restart policy. Record the exit code and the time back to ready.
**Done when:** `results/v0.10/crash-restart.md` shows a non-zero exit, a restart and a served request, with the raw log committed. The release image still rejects the fault flag.
**Learn first:** sticky CUDA errors (700, 719), and why the context cannot recover. Quiz: (1) Why must the process exit and not retry? No landscape note.

### ULIE-333b: 1-hour soak on CPU and T4
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.5 | M | ULIE-331b | NFR-R37, AR-21 |

**Goal:** a 1-hour soak at moderate load shows no growth in memory or KV blocks.
**Steps:**
- Write `tools/soak.py` (the name M5 reuses). It samples RSS, device memory and KV blocks every 10 s.
- Run it on CPU and on the T4. Commit logs and charts to `results/v0.10/soak/`.
**Done when:** `tools/soak.py --check results/v0.10/soak/{cpu,t4}` reports < 1% growth after warm-up for both runs.
**Learn first:** leaks vs warm-up growth. Quiz: (1) Why ignore the first minutes? No landscape note.

### ULIE-334: Load-test gates on CPU
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.8 | L | ULIE-323, ULIE-330 | NFR-SC20, NFR-SC18, NFR-SC19, NFR-M11, UC-04, TB-19 |

**Goal:** the 1/10/50/100-stream gates pass with the fake engine and with the real model on CPU.
**Steps:**
- `tools/loadtest_gates.py` (the name M5 reuses) with pinned `vllm bench serve`. Run the fake engine first, then the model.
- Check `/health` p99 at full load, behaviour at the connection cap, and slow-client timeouts (slowloris test).
- Fix the 1 s, 30 s and 100 ms targets from the first runs and record them in `docs/nfr.md`.
**Done when:** `tools/loadtest_gates.py --target cpu` prints PASS for all four rows, and `tests/load/test_slowloris.py` and `test_conn_cap.py` pass. Results are in `results/v0.10/load-gates/cpu/`.
**Learn first:** client-side bottlenecks (the NFR-P06 client-sanity rule). Quiz: (1) How do you know the limit is the client and not ULIE? Notes: `engines/vllm.md`, `techniques/continuous-batching.md`.

### ULIE-334b: Load-test gates on T4
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.8 | M | ULIE-334, ULIE-318b | NFR-SC20, NFR-M11, NFR-SC21, TB-19 |

**Goal:** the same gates pass on the Kaggle T4.
**Steps:**
- Run the gates on T4 with the real model.
- If the 100-stream gate fails because of the HTTP threads, open the async `HttpServer` decision (Should, NFR-SC21).
**Done when:** `tools/loadtest_gates.py --target t4` prints PASS for all four rows. Results are in `results/v0.10/load-gates/t4/`.
**Learn first:** none beyond ULIE-334.

### ULIE-335: Report rehearsal and REF-T numbers on T4
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.8 | M | ULIE-334b, ULIE-319b, ULIE-321b | NFR-P17, NFR-P12, NFR-P13 |

**Goal:** script and test every L4 run on the T4, and produce the REF-T numbers.
**Steps:**
- Scripts for: 1 vs 32 users; p99 TTFT and TPOT at 32 users; a 4,096-token prompt among 16 short streams; host overhead at 64 users; decode at batch 64; start-up capacity vs formula.
- Run them all on REF-T and save the raw files with `environment.json`.
**Done when:** `tools/check_results.py results/v0.10/t4` passes, and the run script finishes end to end with no manual steps.
**Learn first:** why the roofline predicts 40x but the gate is 3x. Quiz: (1) What limits the batching gain on a small model? (2) TTFT vs TPOT vs ITL? Note: `techniques/continuous-batching.md`.

### ULIE-335b: Rented L4 run: batching gain, SLO, roofline and capacity
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.8 | L | ULIE-335 | NFR-P17, NFR-P12, NFR-P13, NFR-P28, NFR-P08, NFR-P23, UC-04 |

**Goal:** on REF-L (rented L4), show ≥ 3x throughput at 32 users vs one-at-a-time, the latency SLO and capacity, chunked-prefill ITL protection, server overhead, and batch-64 decode as % of roofline.
**Steps:**
- Run the ULIE-335 scripts unchanged. This rental also covers ULIE-336 (about 5-15 h in total).
- Save the raw files with `environment.json`, per the benchmark protocol.
**Done when:** `tools/check_results.py results/v0.10/l4` passes. `results/v0.10/summary.md` has a row for each requirement above, with the batching gain ≥ 3x or the miss marked with its reason.
**Learn first:** rental discipline. Quiz: (1) What must be true before you start paying for the L4? Note: `engines/vllm.md`.

### ULIE-336: Comparison runs vs vLLM, llama.cpp and SGLang on the L4
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.8 | L | ULIE-335b | NFR-P14, NFR-P15, NFR-P16, NFR-P24 |

**Goal:** in the same L4 rental, run the other engines at 1/10/50/100 users.
**Steps:**
- vLLM (defaults and tuned), `llama-server`, and an SGLang shared-prefix run (Should).
- Memory efficiency vs vLLM: max concurrent sequences at 2,048 and 4,096 context, with an equal KV budget (Should).
**Done when:** `tools/check_results.py results/v0.10/compare` passes, with raw files for every engine and setting.
**Learn first:** fair benchmarking (same GPU, same model, defaults and tuned, warm-up). Quiz: (1) Why publish both defaults and tuned settings? (2) What makes a comparison unfair? Notes: `engines/vllm.md`, `engines/llama-cpp.md`, `techniques/prefix-caching.md`.

### ULIE-336b: MVP report
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.8 | M | ULIE-336 | NFR-P14, NFR-P15, NFR-P24 |

**Goal:** write the first full report, including misses and the gap to vLLM explained from profiles.
**Steps:**
- `results/v0.10/report.md`: every row links its raw files. Misses are included.
**Done when:** `tools/check_results.py --report results/v0.10/report.md` passes: every row links an existing raw file.
**Learn first:** reading a profile to explain a gap. Quiz: (1) Name two causes of a throughput gap that a profile would show. No landscape note.

### ULIE-336c: Grafana compose demo (Should)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.8 | M | ULIE-311c, ULIE-331 | NFR-M20, NFR-M17, NFR-M19, UC-13 |

**Goal:** `deploy/monitoring/` compose (ULIE + Prometheus + Grafana) with TTFT, TPOT and KV panels.
**Steps:**
- Compose file and one dashboard JSON. Pinned vendor exporter on GPU hosts.
- Doc note: NVML "GPU utilisation" means "a kernel was running".
**Done when:** a CI smoke test runs `docker compose -f deploy/monitoring/compose.yml up -d` and checks that Prometheus has the `ulie_` series and Grafana loads the dashboard.
**Learn first:** PromQL `histogram_quantile`. Quiz: (1) Why compute percentiles in PromQL and not in the engine? No landscape note.

### ULIE-336d: M3 exit check, write-up and sign-off
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E3.8 | M | ULIE-336b, ULIE-336c, ULIE-332, ULIE-332b, ULIE-332c, ULIE-332e, ULIE-332f, ULIE-333, ULIE-333b, ULIE-328 | NFR-SC20 |

**Goal:** run every M3 exit check, write up M3 with its misses, and get owner sign-off.
**Steps:**
- Tick each of the 13 exit rows with a link, or write a reason.
- Draft the M3 write-up, then owner review.
**Done when:** `tools/check_traceability.py --milestone M3` reports every M3 Must row linked to a passing test or result. The owner's sign-off commit exists.
**Learn first:** none.

## 7. M4: Models and optimisation (v0.11-v0.14)
**Goal:** the same Q4_K_M GGUF file served by ULIE and llama.cpp side by side; KV capacity before and after int8 KV. Since 2026-11-26 M4 also holds the **mini-SGLang items**: RadixAttention (437a-c), overlap scheduling (436a-c) and beam search (438a-b).
**Hardware:** laptop CPU, Kaggle T4, then one rented RTX 4090/L4 session (434b, about 20-30 h). **Cost:** ~$10-20.
**Size:** 66 tickets (7 L, 49 M, 10 S): about 68 days. The Must path is about 16 days: 401, 402a, 402b, 403, 405, 408, 409, 410, 411a-c, 412, 419 (FR-M84, only if GGUF ships), 434a/b (the Mistral part) and 435a/b.
**Notes:**
- int8 KV is planned as Must (FR-K11, FR-G14), pending the owner (open point O-5).
- Slip order if effort runs over (PRD 4.8): own prefill (431a-c), INT4 (429-430c), sliding window and MoE (425a-428b), GGUF (417a-424), then the mini-SGLang items (436-438) last, because the owner asked for them.
- NFR-M16 (ITT/VTune markers, Could) has no ticket and moves to v1.x unless time is left.

### v0.11: More model families and decoding extras

### ULIE-401: RoPE table builders for `linear`, `llama3` and `yarn`
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.1 | M | M3 closed | FR-M05, FR-M21, FR-M22 |

**Goal:** the host builds the cos/sin table for every RoPE scaling type, and one RoPE kernel serves them all.
**Steps:**
- Add `linear`, `llama3` and `yarn` builders next to `default` in the config normaliser path.
- Read all three config spellings (`rope_scaling.type`, `rope_type`, `rope_parameters`). This covers risk RK-18.
- Keep refusing `longrope`, `dynamic` and `mrope` with an error that names the key.
- Make HF reference tables with a script in `tools/` and commit them as fixtures.

**Done when:** `ctest -R rope_table` passes. Each builder matches the HF `transformers` table within 1e-6. Each spelling has its own parse test, and each unbuilt type has its own refusal test.
**Learn first:** why RoPE scaling stretches the frequencies, and what `llama3` does differently per band. Quiz: "Why can one kernel serve every scaling type?" "What does `factor` change in `linear`?" Note: docs/research/landscape/techniques/attention-variants.md.

### ULIE-402a: Model-path check script and CI job
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.1 | S | M3 closed | AR-15, UC-20 |

**Goal:** CI proves that a PR labelled as a model PR changes only `src/models/`, tests and docs.
**Steps:**
- Add `tools/check_model_paths.sh <base>`. It fails if the diff touches the scheduler, KV, server or backends.
- Run it in CI on PRs that carry the `model` label.
- Add a self-test with two planted diffs: one that should pass and one that should fail.

**Done when:** `tests/tools/check_model_paths_test.sh` passes. The planted change to `src/models/` exits 0, and the planted change to `src/runtime/` exits non-zero.
**Learn first:** why a new family should be a registry entry only. Quiz: "Which directories may a model PR touch?" Note: none.

### ULIE-402b: Llama 3.x registry entry and golden tests
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.1 | M | 401, 402a | FR-M03, FR-M41, FR-M40, AR-15, UC-20 |

**Goal:** `LlamaForCausalLM` loads through a registry entry only.
**Steps:**
- Add the registry entry: config normaliser, HF weight-name map and `llama3` RoPE.
- Add a tiny random `LlamaForCausalLM` golden test and a SmolLM2-135M golden test to CPU CI.
- Add a comparison-only Llama-3.2-1B golden job that uses the HF token as a CI secret. FP32 on the laptop needs about 5 GB, so no rental is needed.

**Done when:** `ctest -L golden -R llama` passes on CPU. `tools/check_model_paths.sh origin/main` exits 0 on this PR. The Llama-3.2-1B comparison job log is committed.
**Learn first:** what "Llama-layout" means. Quiz: "What are the 4 parts of a registry entry?" Note: docs/research/landscape/engines/llama-cpp.md (§4, model support).

### ULIE-403: Mistral through the Llama-layout builder
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.1 | S | 402b | FR-M16, AR-15, UC-20 |

**Goal:** `MistralForCausalLM` runs through the same builder. If the config sets a sliding window, the load is refused until ULIE-425b lands.
**Steps:**
- Add the registry entry and a tiny random `MistralForCausalLM` golden test.
- Refuse a non-null `sliding_window` with an error that names the key.
- Record the Mistral-7B-Instruct-v0.3 real-weights golden test as a rented-GPU item for ULIE-434b. Its config has `sliding_window: null`, so it does not need ULIE-425.

**Done when:** `ctest -R golden_mistral_tiny` and `ctest -R mistral_window_refused` pass, and `tools/check_model_paths.sh origin/main` exits 0.
**Learn first:** how Mistral differs from Llama (sliding window, vocab, template). Quiz: "Which Mistral config key would change the maths?" Note: attention-variants.md §3.3.

### ULIE-404: SmolLM3 NoPE layers and partial rotary
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.1 | L | 401 | FR-M04, AR-03 |

**Goal:** RoPE can be switched on or off per layer, and `partial_rotary_factor` rotates only part of each head.
**Steps:**
- Add a per-layer RoPE flag to `ModelConfig` and the layer builder.
- Add a rotary-dimension argument to the RoPE op, its CPU twin and the CUDA kernel (AR-03 grid).
- Make tiny random checkpoints with NoPE layers and partial rotary, and add golden tests.
- Run the SmolLM3-3B FP16 golden test on the T4. It fits in 16 GB.

**Done when:** `ctest -R golden_smollm3_tiny` passes on CPU. The RoPE grid passes on the T4 with rotary_dim < head_dim. The log of `ctest -L golden -R smollm3_3b` on the T4 is committed.
**Learn first:** why some models drop RoPE in some layers. Quiz: "With partial rotary 0.5 and head_dim 128, how many dims rotate?" Note: attention-variants.md.

### ULIE-405: R1-Distill reasoning split and the model licence in `model_loaded`
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.1 | M | M3 closed | FR-A25, FR-M11, NFR-LG19 |

**Goal:** DeepSeek-R1-Distill-Qwen-1.5B splits its `<think>` output correctly, and the load log names the model licence when one is found.
**Steps:**
- Check the R1-Distill licence before use. model-support.md says "to check". Record the result in the model table.
- Add think markers to its registry entry. Add golden tests, including a tag split across two tokens.
- Read the licence from the model card or config and add it to the `model_loaded` event. Log only, never enforce.

**Done when:** `ctest -R reasoning_r1` passes. `ctest -R model_loaded_licence` passes for Qwen3 (licence logged) and for a fixture with no licence (field absent, no error).
**Learn first:** how a streaming splitter handles a tag split across tokens. Quiz: "Why can't you split on whole strings when streaming?" No landscape note.

### ULIE-406a: Prompt logprobs from prefill
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.9 | M | M3 closed | FR-D11 |

**Goal:** the engine returns the logprob of every prompt token, including with chunked prefill.
**Steps:**
- Keep the prefill logits for the requested prompt positions and gather each next token's logprob.
- Make it work across chunk edges.
- Add an equivalence test with chunking on and off.

**Done when:** `ctest -R prompt_logprobs` passes. The CPU results match HF `transformers` within the FR-M40 CPU tolerance, and chunked results equal unchunked results.
**Learn first:** what a loglikelihood task scores. Quiz: "Why is the first prompt token's logprob null?" No landscape note.

### ULIE-406b: `echo` on `/v1/completions` and an lm-eval loglikelihood run
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.9 | M | 406a | FR-A23, UC-03, NFR-S19 |

**Goal:** lm-eval loglikelihood tasks run end to end through the server.
**Steps:**
- Add `echo: true` with `logprobs`, and allow `max_tokens: 0`. Keep the `top_logprobs ≤ 20` cap (NFR-S19).
- Capture the request shape lm-eval really sends (it is marked unverified) and write it down.
- Run one small loglikelihood task and compare it with HF.

**Done when:** a unit test passes in which `echo` with `max_tokens: 0` returns N prompt logprobs. `lm_eval --model local-completions --tasks arc_easy --limit 50` against `ulie serve` finishes on CPU, and `tools/compare_lm_eval.py` shows every per-item loglikelihood within the FR-M40 CPU tolerance of `lm_eval --model hf`.
**Learn first:** how lm-eval turns a multiple-choice question into loglikelihood calls. Quiz: "Why does lm-eval send `max_tokens: 0`?" No landscape note.

### ULIE-407a: Per-request token-mask hook
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.9 | M | M3 closed | FR-D12 |

**Goal:** the sampler accepts an allowed-token mask per request per step. This is the seam for grammar decoding later.
**Steps:**
- Add an optional bitmask per sequence to the sampler input, and apply it before top-k/top-p.
- Keep the masked path out of the hot loop when no request uses it.

**Done when:** `ctest -R sampler_mask` passes: a mask that allows one token forces that token. With no mask, the `ulie bench` decode step time stays within 2% of the M3 baseline (median of 5 runs).
**Learn first:** where grammar engines plug into the sampler. Quiz: "Why apply the mask before top-p, not after?" Note: docs/research/landscape/techniques/structured-decoding.md.

### ULIE-407b: `logit_bias` (Could)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.9 | S | 407a | FR-D14, NFR-S19 |

**Goal:** a per-token-id `logit_bias` field, checked against the request limits.
**Steps:**
- Parse `logit_bias`, cap the number of entries, and reject token ids ≥ `vocab_size` with a 400.
- Add the bias to the logits before the mask and sampling.

**Done when:** `ctest -R logit_bias` passes, on fixed logits and with an out-of-range id rejected.
**Learn first:** none new. Quiz: "Why must an id be checked before it reaches the forward pass?" Note: none.

---

### v0.12: Quantized KV, graphs and fusions

### ULIE-408: Quant method as a plug-in unit, with capability gating
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.2 | M | M3 closed | FR-M74, BC-24, BC-14, AR-04, AR-05 |

**Goal:** a quant method is a weight layout plus a loader rule plus kernels, registered with the devices it runs on. An unsupported (method x device) pair, or an unsupported KV dtype, is refused at start-up, and the error names the alternative.
**Steps:**
- Add a `QuantMethod` registry entry type with a `supports(caps)` check.
- Add a KV dtype option (`fp16`, `int8`, `fp8`) gated by device caps.
- Add the BC-14 row 5 test. `--kv-dtype fp8` on a device without `fp8` is refused, and the fix names `--kv-dtype int8`. No flag turns this into an automatic fallback.
- Add fake-caps tests for each feature.

**Done when:** `ctest -R quant_caps` passes. These tests cover the fp8-refusal case that names int8 (BC-14 row 5), the case where no flag makes fp8 fall back, and load failing on a fake device that lacks the method.
**Learn first:** why op choice is fixed at load (no per-token dispatch). Quiz: "What goes wrong if a quant kernel is picked per token?" Note: docs/research/landscape/techniques/quantization.md §9.

### ULIE-409: Quality tool (perplexity, KL, same-top-token)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.2 | L | M3 closed | FR-M75, TB-18, NFR-P03 |

**Goal:** one tool reports WikiText-2 perplexity, KL against the FP16/BF16 run, and the % of identical greedy tokens for any config that changes output.
**Steps:**
- Add `tools/quality`, with a fixed WikiText-2 slice, a fixed small model, and logits dumped by `ulie`.
- The tool refuses to run without `--max-kl` and `--min-same-top`, and fails if a limit is broken.
- Hook it into the benchmark script, so speed numbers are refused for a config that fails (NFR-P03).

**Done when:** `tools/quality --ref fp16 --test fp16` gives KL 0 and 100% same-top on CPU. A planted noisy config fails the gate, and `tools/bench` refuses to publish for it.
**Learn first:** perplexity vs KL vs top-token agreement. Quiz: "Why can perplexity look fine while KL is bad?" Note: quantization.md §7-§8.

### ULIE-410: int8 KV on the CPU reference and in the pool
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.2 | M | 408, 409 | FR-K11, NFR-P25 |

**Goal:** int8 KV with per-token-head symmetric scales works on CPU, and the pool sizes itself for the smaller blocks.
**Steps:**
- Store a scale per (token, KV head) next to each block, and count the scales in the memory estimator.
- Add CPU quantize-on-write and dequantize-in-attention.
- Log capacity at start-up for `fp16` and `int8`.

**Done when:** `ctest -R kv_int8_cpu` passes. The start-up log shows int8 capacity ≥ 1.9x fp16 for Qwen2.5-1.5B. `tools/quality --kv-dtype int8` passes its stated limit on CPU.
**Learn first:** why per-token-head scales, and where the bytes go. Quiz: "How many scale bytes per token for 2 KV heads, 28 layers?" Note: quantization.md §3.9; docs/research/landscape/techniques/paged-attention.md.

### ULIE-411a: int8 quantize inside the CUDA KV-write kernel
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.2 | M | 410 | FR-G14, FR-K11, AR-03 |

**Goal:** the KV-write kernel writes int8 values and scales directly.
**Steps:**
- Add int8 output and scale computation to the KV-write kernel.
- Extend the KV-write grid against the CPU twin.

**Done when:** the KV-write grid with int8 passes 100% on the T4: values bit-exact, scales within 1 ulp.
**Learn first:** symmetric quantization in one pass. Quiz: "Why compute the scale per token-head, not per block?" Note: quantization.md §3.9.

### ULIE-411b: int8 KV in own paged decode
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.2 | M | 411a | FR-G14, FR-K11, AR-03 |

**Goal:** paged decode loads int8 K/V and dequantizes in registers.
**Steps:**
- Add an int8 load path to own paged decode.
- Extend the shared attention grid with int8 KV.

**Done when:** the decode grid with int8 KV passes 100% against the CPU twin on the T4.
**Learn first:** fusing dequant into the attention inner loop. Quiz: "Why is a separate dequant pass a memory-bandwidth loss?" Note: docs/research/landscape/techniques/flashinfer.md (KV dtypes).

### ULIE-411c: int8 KV in own paged prefill, plus a no-dequant-kernel check
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.2 | M | 411b | FR-G14, FR-K11, AR-03 |

**Goal:** the int8 path is complete with no separate dequant pass.
**Steps:**
- Add an int8 load path to own simple paged prefill, and extend its grid.
- Add `tools/check_no_dequant_kernel.sh`. It runs `nsys` on one decode step and greps the kernel list.

**Done when:** the prefill grid with int8 passes 100% on the T4, and `tools/check_no_dequant_kernel.sh` exits 0.
**Learn first:** reading an nsys kernel summary. Quiz: "Which kernel names would show a hidden dequant pass?" Note: flashinfer.md.

### ULIE-412: int8 KV capacity and quality report on the T4
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.2 | M | 409, 411c | FR-K11, FR-M75, NFR-P25, NFR-SC15 |

**Goal:** publish int8 KV capacity, speed at 4K context, and KL against 16-bit KV on the T4.
**Steps:**
- Run the quality tool for fp16 and int8 KV.
- Measure tokens in cache and the number of 4K sequences, and compare them with the planning numbers (±10%).
- Commit the results under `results/` following the benchmark protocol.

**Done when:** the committed results file shows int8 capacity ≥ 1.9x, KL within the stated limit, and the capacity table within 10% of measurement. Misses go in the write-up.
**Learn first:** the capacity formula in memory-and-kv-cache F1. Quiz: "Why is the gain 1.9x and not 2x?" Note: quantization.md §7.

### ULIE-413a: FP8 E4M3 KV on the CPU twin
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.2 | M | 410 | FR-K12 |

**Goal:** a CPU reference for E4M3 KV (emulated rounding with a per-token-head scale), so the GPU path has a twin to test against.
**Steps:**
- Add E4M3 encode/decode with round-to-nearest-even and saturation.
- Add quantize-on-write and dequantize-in-attention for `fp8` on CPU (test-only device caps).

**Done when:** `ctest -R kv_fp8_cpu` passes: the encoder matches a reference table for all 256 codes, and `tools/quality --kv-dtype fp8` runs on CPU.
**Learn first:** E4M3 vs int8. Quiz: "What does an FP8 scale buy you over raw E4M3?" Note: quantization.md §3.7.

### ULIE-413b: FP8 E4M3 KV in CUDA kernels (sm89+)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.2 | M | 411c, 413a | FR-K12, FR-G14, BC-24 |

**Goal:** FP8 KV write and attention paths, compiled for sm89+ only and refused everywhere else.
**Steps:**
- Add E4M3 paths to KV write, decode and prefill, guarded by the build architecture.
- Run the grid, quality tool and capacity on the L4 in ULIE-434b.

**Done when:** a CUDA build with `CMAKE_CUDA_ARCHITECTURES="75;89"` succeeds in CI. On the T4, `--kv-dtype fp8` is refused and the error names int8 (a real-device BC-24 check). The L4 numbers arrive in 434b.
**Learn first:** why there is no FP8 on the T4. Quiz: "Which compute capability first has FP8 tensor cores?" Note: quantization.md §3.7.

### ULIE-414a: CUDA graph capture for decode at batch 1
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.3 | M | M3 closed | FR-E06, FR-E07 |

**Goal:** a decode step can replay a captured graph. Graphs are opt-in (`--cuda-graphs`) until they are proven.
**Steps:**
- Move decode inputs and outputs into fixed persistent buffers (risk WL-06: stale pointers).
- Capture and replay at batch 1.
- Add an on/off equivalence test.

**Done when:** `ctest -R cuda_graph_equiv` on the T4 gives identical greedy tokens with graphs on and off, and logprobs within the FR-E07 GPU rule.
**Learn first:** launch overhead. Quiz: "Why must buffers be persistent?" Note: docs/research/landscape/techniques/cuda-graphs.md.

### ULIE-414b: Graph buckets, padding and step-time report
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.3 | M | 414a | FR-E06, FR-E07, NFR-P19 |

**Goal:** one graph per batch-size bucket (1, 2, 4, 8, ...), with the batch padded up to the bucket.
**Steps:**
- Capture each bucket at start-up, and pad up to the next bucket.
- Run the equivalence test on a mixed trace.
- Measure step time at batch 1, 2, 4 and 8, on and off.

**Done when:** the mixed-trace equivalence test passes on the T4, and the `ulie bench` results file for batch 1-8, on and off, is committed with misses included.
**Learn first:** why graphs help small batches most. Quiz: "What does padding to a bucket cost?" Note: cuda-graphs.md; docs/research/landscape/engines/vllm.md.

### ULIE-415: Fusion: residual add + RMSNorm
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.3 | M | 414b | FR-G15, NFR-P19, AR-03 |

**Goal:** one kernel does residual add and RMSNorm. It is kept only if it measures faster.
**Steps:**
- Write the fused kernel and its CPU twin, and add them to the grid.
- Measure step time before and after in `ulie bench`, with graphs on and off.

**Done when:** the grid passes 100% on the T4, and the before/after results are committed (a miss counts as a result).
**Learn first:** fusing memory-bound ops, and counting the bytes moved. Quiz: "How many HBM reads does fusion save per layer?" Note: vllm.md (custom ops).

### ULIE-416: Fusion: RoPE + KV write
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.3 | M | 404, 411c, 415 | FR-G15, NFR-P19, AR-03 |

**Goal:** RoPE is applied while K is written into the paged cache (fp16 and int8), and the gain is measured.
**Steps:**
- Fuse the RoPE kernel into KV write for all RoPE types from ULIE-401, plus partial rotary and NoPE layers from ULIE-404.
- Run the grid against the CPU twin.
- Measure step time before and after.

**Done when:** the grid passes on the T4 for fp16 and int8 KV, including rotary_dim < head_dim. The before/after results are committed.
**Learn first:** why the rotated K, not the raw K, is what gets cached. Quiz: "What breaks in the prefix cache if RoPE is applied after caching?" Note: paged-attention.md.

---

### v0.13: GGUF

### ULIE-417a: GGUF v3 parser (header, key-values, tensor info)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.4 | M | M3 closed | FR-M36, NFR-S05 |

**Goal:** a little-endian GGUF v3 parser behind `WeightSource`, using checked arithmetic.
**Steps:**
- Parse the header, key-values and tensor info, with checked offsets and checked multiplication.
- Refuse big-endian files and other versions.

**Done when:** `ctest -R gguf_parse` passes. The fields of a Qwen3-0.6B F16 GGUF match `gguf-py` output, and a big-endian file and a v2 file are each refused.
**Learn first:** the GGUF file layout. Quiz: "Where does tensor data start?" Note: llama-cpp.md §3-§4.

### ULIE-417b: GGUF caps, architecture mapping and an F16 load
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.4 | M | 417a | FR-M36, NFR-S05, FR-M20 |

**Goal:** enforce every NFR-S05 cap, and map `general.architecture` to the registry.
**Steps:**
- Enforce the caps: alignment ≤ 1 MiB and a power of two, strings ≤ 64 MB, capped array lengths, dims ≤ 4, validated type enums, no divide by zero.
- Map `general.architecture` to the registry.

**Done when:** `ctest -R gguf_reader` passes. There is one negative test per cap, each rejected with a named error, and a Qwen3-0.6B F16 GGUF loads.
**Learn first:** why each cap exists. Quiz: "Why must alignment be a power of two?" Note: llama-cpp.md (weaknesses).

### ULIE-418: GGUF fuzz target and CVE-pattern tests
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.4 | M | 417b | NFR-S05 |

**Goal:** the GGUF reader has its own libFuzzer target, and regression tests that rebuild known llama.cpp CVE patterns.
**Steps:**
- Add `fuzz/gguf_fuzz.cpp` with a seed corpus of small valid files, and add it to the CI fuzz job.
- Write tests for overflowing array lengths, huge dims and bad offsets.
- Run under ASan/UBSan.

**Done when:** a 1-hour local run (`./gguf_fuzz -max_total_time=3600`) finds no crashes, and the CVE-pattern tests pass under sanitizers in CI.
**Learn first:** why model files are an attack surface. Quiz: "How does an integer overflow in an array length become a heap overflow?" Note: llama-cpp.md (weaknesses).

### ULIE-419: GGUF dequant for F32, F16, BF16 and Q8_0, and refusal of other types
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.4 | M | 417b | FR-M80, FR-M81, FR-M84 |

**Goal:** the simple types dequantize bit-for-bit like ggml, and any type outside the fixed list stops the load.
**Steps:**
- Build ggml (MIT, pinned) as a test-only oracle.
- Write per-type dequant, with tests over random blocks.
- Add an error that names the tensor and type and lists the supported types.

**Done when:** `ctest -R gguf_dequant_simple` passes bit-exact, and loading small Q4_0 and IQ4_XS fixture files both fail with the named error.
**Learn first:** the Q8_0 block layout (32 values + 1 scale). Quiz: "Bytes per weight in Q8_0?" Note: quantization.md §3.8.

### ULIE-420a: Q4_K dequant
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.4 | M | 419 | FR-M80, FR-M81 |

**Goal:** K-quant super-block parsing (6-bit sub-scales and mins) and Q4_K dequant, bit-for-bit like ggml.
**Steps:**
- Implement the shared super-block scale unpacking, then Q4_K.
- Write down every layout fact that differed from the research notes (risk RK-15).

**Done when:** `ctest -R gguf_dequant_q4k` passes bit-exact on random blocks.
**Learn first:** how K-quant super-blocks nest scales. Quiz: "How many bits per weight does Q4_K really use?" Note: quantization.md §3.8.

### ULIE-420b: Q5_K and Q6_K dequant, and a real-file check
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.4 | M | 420a | FR-M80, FR-M81 |

**Goal:** the other two K types needed by Q4_K_M files.
**Steps:**
- Add the high-bit planes for Q5_K and Q6_K.
- Test over every block of one real Q4_K_M file.

**Done when:** `ctest -R gguf_dequant_kquant` passes bit-exact for all three K types, on random data and on the real file.
**Learn first:** mixed-type GGUF files. Quiz: "Why does a Q4_K_M file also contain Q6_K tensors?" Note: llama-cpp.md §4.

### ULIE-421a: GGUF weight-name column
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.4 | M | 419 | FR-M36, FR-M20 |

**Goal:** `blk.N.*` names map to the same internal weights as the HF names.
**Steps:**
- Fill the GGUF column of the weight map for Qwen3 and Llama.
- Compare F16 GGUF tensors with the safetensors tensors after mapping. Do not undo any permutation yet.

**Done when:** `ctest -R gguf_names` passes. Every tensor is mapped, and the non-Q/K tensors are equal to their safetensors twins.
**Learn first:** GGUF tensor naming. Quiz: "Which HF name does `blk.0.attn_q.weight` come from?" Note: llama-cpp.md §9.

### ULIE-421b: Q/K permutation decided by logits
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.4 | M | 421a | FR-M37, FR-M40 |

**Goal:** for each architecture, a logits comparison decides whether llama.cpp's Q/K permutation must be undone. Assume nothing.
**Steps:**
- Run logits with and without the un-permute, and keep the option that matches safetensors.
- Record the result per architecture in the registry entry.

**Done when:** F16 GGUF Q/K tensors equal the safetensors tensors after the chosen mapping, and the GGUF golden logits match within the FR-M40 CPU tolerance for Qwen3 and Llama.
**Learn first:** what the converter permutes and why. Quiz: "What symptom would a wrong Q/K permutation give?" Note: llama-cpp.md §9.

### ULIE-421c: HF tokenizer for GGUF models
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.4 | S | 421a | FR-M55 |

**Goal:** GGUF models use the matching HF repo's `tokenizer.json` by default.
**Steps:**
- Add a `--tokenizer` argument and a default lookup of the matching repo.
- Refuse to load if no tokenizer is found, with an error that says how to fix it.

**Done when:** the golden-id tokenizer test passes for the GGUF Qwen3 model, and the missing-tokenizer test passes.
**Learn first:** why vLLM advises the HF tokenizer. Quiz: "What can go wrong with `tokenizer.ggml.*` keys?" Note: llama-cpp.md.

### ULIE-422a: AVX2 dequant + dot kernels for Q8_0 and Q4_K
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.4 | M | 420a | FR-G16, AR-03 |

**Goal:** CPU matmuls read Q8_0 and Q4_K blocks directly.
**Steps:**
- Write AVX2 dequant + dot-product kernels for Q8_0 and Q4_K.
- Run the kernel-vs-reference grid.

**Done when:** `ctest -R gguf_cpu_gemv` passes the grid for Q8_0 and Q4_K.
**Learn first:** why decode is memory-bound, so 4-bit weights speed it up. Quiz: "Expected batch-1 speed-up from F16 to Q4_K, roughly?" Note: llama-cpp.md §7.

### ULIE-422b: Q5_K/Q6_K CPU kernels and a Q4_K_M run on the laptop
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.4 | M | 409, 420b, 421b, 421c, 422a | FR-G16, UC-16, FR-M75 |

**Goal:** a Q4_K_M model runs on the laptop, and its quality and speed are reported.
**Steps:**
- Add AVX2 kernels for Q5_K and Q6_K, and extend the grid.
- Run the quality tool vs F16.
- Compare `ulie bench` with `llama-bench` on the same file.

**Done when:** the grid passes for all four types, `tools/quality` vs F16 passes its stated limit, and both bench results are committed.
**Learn first:** reading `llama-bench` output. Quiz: "Which llama-bench column compares with our decode tok/s?" Note: llama-cpp.md §7.

### ULIE-423: GGUF on the GPU: dequantize to FP16 at load
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.4 | M | 420b, 421b | FR-M83, FR-M80 |

**Goal:** GGUF models run on the T4 by dequantizing every tensor to FP16 at load. Fused GPU kernels stay Could.
**Steps:**
- Dequantize at load, using the CPU code or a simple GPU kernel checked against the CPU twin.
- Load a Q8_0 file and a Q4_K_M file on the T4.
- Report memory use and speed.

**Done when:** on the T4, both files give logits within the FR-M40 GPU tolerance of ULIE's CPU run of the same file. (They are not compared with HF FP16, because quantization changes the logits.) The memory/speed numbers are committed.
**Learn first:** the trade-off of dequant-at-load vs fused kernels. Quiz: "What do you lose by dequantizing at load?" Note: quantization.md §9.

### ULIE-424: Q4_K_M side by side with llama.cpp, plus the GGUF quality CI job
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.4 | M | 409, 422b, 423 | FR-M82, FR-M75, UC-16, NFR-P15 |

**Goal:** the same Q4_K_M file, served by ULIE and by llama.cpp, gives the same greedy output (the M4 headline goal).
**Steps:**
- Pin the llama.cpp version, and run both on CPU and on the T4.
- Report KL vs FP16 from the quality tool, and the batch-1 speed ratio vs llama.cpp (NFR-P15).
- Add one GGUF type to the CPU CI quality job.

**Done when:** `tools/compare_llamacpp.sh` shows greedy output equal to llama.cpp and logits within the FR-M40 GPU tolerance, the results are committed, and the CI quality job is green.
**Learn first:** why identical greedy output is a strong but fragile check. Quiz: "Why might greedy diverge late even when logits are close?" Note: llama-cpp.md §10.

---

### v0.14: Sliding window, MoE, INT4, own prefill, CPU breadth

### ULIE-425a: `SlidingKV` cache kind and block freeing
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.5 | M | M3 closed | FR-K10, FR-M07 |

**Goal:** a per-layer `SlidingKV` kind that frees blocks once they are fully outside the window.
**Steps:**
- Add the `SlidingKV` kind to the per-layer cache spec, sized and indexed separately.
- Free blocks fully outside the window, and keep the prefix-cache ref counts correct.

**Done when:** `ctest -R sliding_kv_invariant` passes. In a long fuzzed trace, the block count per sliding layer stays ≤ ceil(window / block) + 1, and block accounting holds after every step.
**Learn first:** why a sliding window lets KV memory stop growing. Quiz: "Which blocks can be freed with window 4096 and block size 16?" Note: attention-variants.md §3.3.

### ULIE-425b: Window mask on CPU and a mixed-layer tiny model
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.5 | M | 403, 425a | FR-M07 |

**Goal:** per-layer window from `layer_types` (or a model-wide `sliding_window`) in CPU attention.
**Steps:**
- Add the window mask to CPU attention.
- Make a tiny random model with mixed sliding and full layers.
- Lift the ULIE-403 refusal for Mistral configs with a window.

**Done when:** `ctest -R sliding_tiny` matches HF on CPU, and `golden_mistral_tiny_window` passes.
**Learn first:** off-by-one traps at the window edge. Quiz: "Is the window inclusive of the current token?" Note: attention-variants.md §8.

### ULIE-426: Sliding window in own GPU kernels
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.5 | M | 425b | FR-G13 |

**Goal:** own paged decode and prefill apply the window mask per layer.
**Steps:**
- Pass the window per layer to the kernels.
- Extend the shared grid with window cases.
- Optional, in ULIE-434b: a real windowed model (Mistral-7B-v0.1, window 4096) with a prompt longer than 4096. Mistral-7B-Instruct-v0.3 has no window.

**Done when:** the grid passes on the T4, and the tiny sliding model matches HF on the GPU.
**Learn first:** window edges in a tiled kernel. Quiz: "Which tiles can be skipped completely?" Note: attention-variants.md §8.

### ULIE-427a: MoE router and naive expert op on CPU
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.5 | M | M3 closed | FR-M08, FR-G19 |

**Goal:** a softmax top-k router (`norm_topk_prob` true or false), and one MoE op that gathers, runs each expert MLP, and scatters.
**Steps:**
- Write the router and the naive MoE op as one op, so a grouped GEMM can replace it later without changing callers.
- Add unit tests against a NumPy-style reference.

**Done when:** `ctest -R moe_op_cpu` passes with both `norm_topk_prob` settings.
**Learn first:** router, top-k and renormalising. Quiz: "What does `norm_topk_prob` change?" Note: docs/research/landscape/techniques/moe-inference.md §3.1, §3.3.

### ULIE-427b: Qwen3-MoE registry entry
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.5 | S | 427a | FR-M08, FR-M41 |

**Goal:** `Qwen3MoeForCausalLM` loads through the registry.
**Steps:**
- Add the registry entry and a tiny random checkpoint golden test in CPU CI.

**Done when:** `ctest -R golden_qwen3moe_tiny` passes on CPU.
**Learn first:** none new. Quiz: "Which config keys describe the experts?" Note: moe-inference.md.

### ULIE-428a: MoE op on the GPU
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.5 | M | 427a | FR-G19, AR-03 |

**Goal:** a GPU gather/scatter MoE op that passes the kernel grid.
**Steps:**
- Write the GPU version and run the grid against the CPU twin.

**Done when:** the MoE grid passes 100% on the T4, and `golden_qwen3moe_tiny` passes on the GPU.
**Learn first:** why naive MoE is slow (many small GEMMs). Quiz: "How many experts does a batch of 32 touch?" Note: moe-inference.md §3.4-§3.5.

### ULIE-428b: OLMoE registry entry, golden test and speed report
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.5 | M | 427b, 428a | FR-M08, FR-M41, FR-G19 |

**Goal:** OLMoE-1B-7B matches HF, and its speed is reported honestly.
**Steps:**
- Add an `OlmoeForCausalLM` registry entry. It is a different architecture from Qwen3-MoE. Add a tiny random golden test.
- Make the HF FP16 reference on a GPU. FP16 weights are about 14 GB, which is tight on the T4, so use the 4090/L4 in ULIE-434b if it does not fit. The FP32 reference does not fit locally (risk WL-18).
- Report MoE speed vs a dense model of similar active size.

**Done when:** `ctest -R golden_olmoe_tiny` passes on CPU. The OLMoE real-weights golden test passes on the T4 or the rental, and the speed results (misses included) are committed.
**Learn first:** active vs total parameters. Quiz: "Why is a 7B MoE not as fast as a 1B dense model?" Note: moe-inference.md §3.4-§3.5.

### ULIE-429: INT4 GPTQ/AWQ loader as a quant plug-in
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.6 | M | 408 | FR-M73, FR-M74 |

**Goal:** 4-bit, group-size-128 GPTQ and AWQ safetensors load through the `QuantMethod` registry.
**Steps:**
- Read `quantization_config`, then unpack qweight, scales and zeros.
- Add a CPU dequant reference. Make reference tensors with a `tools/` script.
- Refuse other bit widths and group sizes clearly.

**Done when:** `ctest -R int4_loader` passes. CPU-dequantized weights match the reference dequant for a small GPTQ model and a small AWQ model, and a 3-bit fixture is refused.
**Learn first:** GPTQ vs AWQ. Quiz: "What is a group, and why 128?" Note: quantization.md §3.2, §3.4-§3.5.

### ULIE-430a: Own INT4 dequant-GEMV for batch 1
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.6 | M | 429 | FR-G18, AR-03 |

**Goal:** a batch-1 INT4 GEMV on NVIDIA that runs on the T4.
**Steps:**
- Write the dequant-GEMV kernel.
- Run the grid against the CPU twin.

**Done when:** `ctest -R int4_gemv` passes the grid 100% on the T4.
**Learn first:** why INT4 helps batch 1 most. Quiz: "Bytes read per weight at INT4 g128?" Note: quantization.md §7.

### ULIE-430b: Marlin-style INT4 GEMM for batches
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.6 | M | 430a | FR-G18, FR-M73, BC-24 |

**Goal:** integrate a pinned Apache-2.0 Marlin-style kernel behind `supports()`. It needs sm80+.
**Steps:**
- Vendor or fetch the kernel at a pinned commit, and record its licence.
- Register it with `supports()`. On the T4, batches use dequant-GEMV, and the start-up log says so.
- The grid and speed run on the rental (ULIE-434b).

**Done when:** a CUDA build with sm80 succeeds in CI. On the T4, a fake-caps test and a real start-up both show Marlin not selected, with a log line.
**Learn first:** how Marlin lays out weights for tensor cores. Quiz: "Why does Marlin need sm80?" Note: quantization.md §7.

### ULIE-430c: INT4 quality and speed report on the T4
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.6 | S | 409, 430a | FR-M73, FR-M75 |

**Goal:** INT4 quality and batch-1 speed reported against FP16.
**Steps:**
- Run the quality tool and `ulie bench` for GPTQ and AWQ vs FP16.

**Done when:** PPL/KL/same-top within the stated limit, plus speed, are committed for both formats.
**Learn first:** none new. Quiz: "Where does the INT4 speed-up disappear as the batch grows?" Note: quantization.md §7.

### ULIE-431a: Tiled online-softmax attention on the CPU twin
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.7 | M | M3 closed | FR-G12 |

**Goal:** the FlashAttention algorithm proven on CPU before any CUDA work.
**Steps:**
- Write tiled, causal, online-softmax attention in the CPU twin.
- Check it against plain attention.

**Done when:** `ctest -R flash_cpu` matches plain attention within 1e-5 over the shape grid.
**Learn first:** the online softmax rescale. Quiz: "Why does FlashAttention never write the N x N matrix?" Note: docs/research/landscape/techniques/flash-attention.md.

### ULIE-431b: Own FlashAttention-style prefill kernel
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.7 | L | 431a | FR-G12, AR-03 |

**Goal:** a CUDA kernel with shared-memory tiles and causal skip. It sits behind a flag and is never the default.
**Steps:**
- Write the kernel and pass the shared grid.

**Done when:** the grid passes 100% on the T4 with `--prefill-kernel own-flash`.
**Learn first:** shared-memory tiling. Quiz: "Which tiles does the causal skip avoid?" Note: flash-attention.md.

### ULIE-431c: Own prefill speed and MFU report
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.7 | S | 431b | FR-G12, NFR-P11 |

**Goal:** publish the gap to the libraries.
**Steps:**
- Measure speed vs own simple prefill and vs FlashInfer, and MFU at 512 and 4096 tokens.

**Done when:** the speed/MFU table is committed with the gap stated.
**Learn first:** computing MFU. Quiz: "What peak do you divide by on a T4?" Note: flash-attention.md.

### ULIE-432a: AVX-512 variant picked at start-up
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.8 | M | M3 closed | FR-G03, NFR-SC31 |

**Goal:** one archive picks AVX-512 when the CPU has it, and AVX2 otherwise.
**Steps:**
- Build the kernel files per ISA, and dispatch once at start-up with a log line.
- In CI, run the AVX-512 path under Intel SDE (or on a runner checked for `avx512f` in `/proc/cpuinfo`), so the test cannot silently skip.

**Done when:** the CI AVX-512 job logs `cpu_variant=avx512`, the laptop logs `avx2`, and op outputs match the reference in both.
**Learn first:** why the dispatch happens once at start-up, not per call. Quiz: "Why ship both variants in one archive?" No landscape note.

### ULIE-432b: ARM NEON memory-bound kernels
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.8 | L | 432a | BC-20 |

**Goal:** arm64 runs NEON versions of the memory-bound ops.
**Steps:**
- Add NEON RMSNorm, RoPE, softmax, SiLU-mul and the sampler.
- Run the op tests on the arm64 CI runner.

**Done when:** the arm64 CI job passes all op tests against the CPU reference.
**Learn first:** NEON vs AVX2 register width. Quiz: "How many fp32 lanes does a NEON register hold?" No landscape note.

### ULIE-433a: Thread communicator
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.8 | M | M3 closed | AR-10, NFR-SC04 |

**Goal:** a thread `Communicator` (all-reduce, all-gather) behind the existing seam.
**Steps:**
- Implement it with 2 worker threads and a barrier.
- Add unit tests over random tensors.

**Done when:** `ctest -R thread_comm` passes, and its results equal a plain sum/concat.
**Learn first:** collective operations. Quiz: "What is the difference between all-reduce and all-gather?" Note: docs/research/landscape/techniques/tensor-parallelism.md.

### ULIE-433b: CPU TP=2 golden test
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.8 | M | 433a | NFR-SC04, AR-10 |

**Goal:** tensor parallelism with 2 CPU threads gives the same output as TP=1.
**Steps:**
- Apply the column/row sharding rules and local head counts.
- Run golden tests at TP=1 and TP=2.

**Done when:** `ctest -R tp2_cpu` shows logits matching TP=1 within the FR-M40 CPU tolerance.
**Learn first:** column vs row parallel, and where the all-reduce goes. Quiz: "How many all-reduces per layer in Megatron-style TP?" Note: tensor-parallelism.md.

---

### Mini-SGLang items (added 2026-11-26)

These three items were approved by the owner on 2026-11-26 (ADR-0016 and ADR-0017 amendments). They are Should. They slip last among the M4 Shoulds, after GGUF.

### ULIE-436a: Profile host time per step on the T4
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.10 | S | 414b | NFR-P28, FR-S21 |

**Goal:** measure how long the GPU waits for the CPU between decode steps, before building the overlap loop.
**Steps:**
- Capture Nsight Systems traces of decode at batch 1 and 32 on the T4, with and without CUDA graphs.
- Report per step: CPU time in `schedule`, `prepare_inputs`, `sample` result handling and `detokenize`, and the GPU idle gap.
- This T4 profile is a pre-check; the NFR-P28 verdict is measured on REF-L.
- Write a go or no-go note: build the overlap loop if the idle gap is above 5% of step time at either batch size.

**Done when:** `results/v0.14/host-overhead-t4/` holds both traces, a summary JSON with the idle gap %, and `environment.json`, and `tools/check_results.py` passes on it.
**Learn first:** reading host gaps in an Nsight timeline. Quiz: (1) Why does a 0.6B model show more idle time than a 7B model? (2) What does a CUDA graph remove, and what does it leave? Notes: `engines/sglang.md` §4.4, `techniques/continuous-batching.md` §8, `techniques/cuda-graphs.md`.

### ULIE-436b: Future-token map and one-step-late result handling
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.10 | L | 436a | FR-S21, FR-S10, AR-08 |

**Goal:** the engine loop can plan and launch step N+1 before it reads the results of step N, with the same output.
**Steps:**
- Add a device-side future-token buffer, one slot per persistent-batch row. Step N writes its sampled ids there, and step N+1 reads its input ids from it.
- Move stop checks, streaming and cancel for step N to after the launch of step N+1. Drop any token made after a stop.
- Free blocks logically at once, but reuse them physically only after the step that may read them has finished (an event per step).
- Add an async mode to `FakeExecutor` that returns results one step late, so the scheduler suite runs with overlap on in CPU CI.

**Done when:** `ctest -R "engine_scheduler|engine_cancel|engine_seq_group"` passes with `--overlap` on the async fake executor, and a stop test shows no token after the stop string reaches the client.
**Learn first:** SGLang's overlap loop and its `FutureMap`. Quiz: (1) How does step N+1 get its input ids without the CPU waiting? (2) Why can a freed block not be reused at once? Notes: `engines/sglang.md` §4.4, `engines/vllm.md` §4.3.

### ULIE-436c: Overlap loop on CUDA and the before/after report
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.10 | M | 436b | FR-S21, NFR-P28, FR-E07 |

**Goal:** the overlap loop runs on the T4, gives the same output, and is measured. It becomes the default only if it is faster.
**Steps:**
- Run the CUDA executor with a launch stream and a copy stream and one event per step.
- Run the golden suite and the GPU A/B matrix with overlap on.
- Measure step time and the idle gap at batch 1 and 32, on and off. Record the default choice in the v0.14 write-up.

**Done when:** on Kaggle T4, `ctest -L gpu -R "golden_qwen25_t4_paged|ab_features_cuda"` passes with `--overlap`, and `results/v0.14/overlap-t4/` (before and after, misses included) passes `tools/check_results.py`.
**Learn first:** what overlap can and cannot hide. Quiz: (1) Why does overlap help less once the batch is compute-bound? Note: `engines/sglang.md` §7 (published overlap numbers and their conditions).

### ULIE-437a: `RadixTreeIndex` behind `PrefixIndex`
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.10 | L | M3 closed | FR-K20, FR-K07, NFR-S23 |

**Goal:** a radix-tree prefix index (SGLang RadixAttention) that passes the same interface suite as the hash chain.
**Steps:**
- Nodes hold runs of whole blocks. Insert splits a node where two prompts diverge. Match walks the tree and compares tokens.
- Key each tenant's subtree by the tenant salt, so tenants never share nodes.
- Evict leaves with ref count 0 in LRU order, so a prefix's tail goes before its head.
- Select the index with `--prefix-index hash|radix` (default `hash`).

**Done when:** `ctest -R cache_prefix_index` passes for both indexes, and `ctest -R ab_prefix_cache` gives identical greedy output for no cache, hash and radix on CPU.
**Learn first:** radix trees vs hash chains. Quiz: (1) Two prompts share 40 tokens with block size 16. How many blocks does each index reuse? (2) Why evict leaves first? Notes: `engines/sglang.md` §4.1, `techniques/prefix-caching.md` §3.3.

### ULIE-437b: Partial-block prefix reuse through copy-on-write
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.10 | M | 437a, ULIE-322a | FR-K20, FR-K19 |

**Goal:** a radix match that ends inside a block reuses that block, and the first write copies it.
**Steps:**
- Let a match return a partial last block with its token count. The new request takes a ref and calls `ensure_writable` before its first write.
- Add tests where the match ends mid-block and where two requests extend the same partial block at once.

**Done when:** `ctest -R "cache_radix_partial|ab_prefix_cache"` passes: outputs equal the no-cache run, and the block counter shows the partial block was shared and then copied once.
**Learn first:** why the hash chain can only share full blocks. Quiz: (1) What would go wrong without the copy? Note: `techniques/prefix-caching.md` §8 ("partial block cached").

### ULIE-437c: Hash vs radix on the T4
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.10 | S | 437b | FR-K20, NFR-P18, NFR-P16 |

**Goal:** measure hit rate and TTFT for both indexes, and choose the default from the numbers.
**Steps:**
- Run `ulie bench shared-prefix` and a multi-turn chat workload with `--prefix-index hash` and `radix`.
- If the session allows, add SGLang with radix cache on and off on the same workload (NFR-P16, Should).

**Done when:** `results/v0.14/radix-vs-hash-t4/` passes `tools/check_results.py`, and the v0.14 write-up states the default and why.
**Learn first:** when radix finds hits the hash chain misses. Quiz: (1) Which workload favours radix most? Note: `techniques/prefix-caching.md` §7.

### ULIE-438a: Beam search on CPU
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.10 | L | ULIE-322b | FR-S20, FR-K19 |

**Goal:** beam search with width `n` that matches HF beams, with beams sharing KV blocks.
**Steps:**
- Each step, score `n` × top-`2n` candidates by total logprob (with `length_penalty`). Keep the best `n`.
- A kept candidate forks its parent beam (ULIE-322a); a dropped beam releases its blocks.
- Stop on EOS per beam, keep finished beams in a heap, and end when no live beam can beat the worst finished one (HF `early_stopping=False` rule).

**Done when:** `ctest -R beam_search_cpu` passes: width 1 equals greedy, and width 4 on the tiny model and on Qwen3-0.6B (short prompts) equals HF `generate(num_beams=4, do_sample=False)` token for token in FP32.
**Learn first:** beam search and its length penalty. Quiz: (1) Why does beam search share more KV than parallel sampling? (2) What does `length_penalty` < 1 favour? Note: `techniques/paged-attention.md` §3.5 and §7 (the paper's beam-search memory savings).

### ULIE-438b: Beam search API and T4 run
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.10 | M | 438a, ULIE-322c, ULIE-322d | FR-S20, NFR-S19 |

**Goal:** `use_beam_search` and `length_penalty` work on the API, and the memory saving is measured.
**Steps:**
- Accept the two ULIE extension fields (api.md). `n` is the beam width under `max-n`. `stream: true`, `temperature` > 0 or `logprobs` with beam search get 400 naming the field.
- On the T4, run width 4 and record peak KV blocks against 4 unshared copies.

**Done when:** `pytest tests/api/test_beam_search.py` passes on CPU (one negative test per rejected field), and on Kaggle T4 the width-4 run is logprob-close to the CPU run, with the peak-block numbers in `results/v0.14/beam-t4/`.
**Learn first:** none new. Quiz: (1) Why is streaming hard for beam search? Note: `techniques/paged-attention.md` §7.

---

### Milestone close

### ULIE-434a: Rental run script and T4 dry run
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.1/E4.2 | M | 403 | FR-M16, NFR-P25 |

**Goal:** no paid time is wasted.
**Steps:**
- Write `tools/rental_m4.sh`. It sets up the environment, downloads weights, runs each item, and saves results with `environment.json`.
- Each item is skipped cleanly if its ticket has not landed.
- Dry-run it on the Kaggle T4 with small models.

**Done when:** `tools/rental_m4.sh --dry-run` finishes on the T4 and produces a results folder in the protocol format.
**Learn first:** re-read the benchmark protocol. Quiz: "What must a results file record so the run can be reproduced?" Note: none.

### ULIE-434b: Rented-GPU milestone session
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E4.1/E4.2 | M | 434a; uses whichever of 413b, 426, 428b, 430b have landed | FR-M16, FR-K12, BC-24, NFR-P25, NFR-SC15 |

**Goal:** in one planned rental session (RTX 4090/L4, about $10-20), do everything a T4 cannot show.
**Steps:**
- Must: run the Mistral-7B-Instruct-v0.3 golden test, with the HF reference made on the same GPU in FP16/BF16 (FR-M40 GPU tolerance).
- Should, if landed: the FP8 KV grid, quality and capacity on the L4 (a real BC-24 check), the Marlin INT4 grid and speed, OLMoE, and Mistral-7B-v0.1 with its window.

**Done when:** all results are committed under `results/` with environment and versions, and the cost is logged.
**Learn first:** none new. Quiz: "Which items need sm89, and which need only 24 GB?" Note: none.

### ULIE-435a: Load-test gates, regression budget and milestone checks
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| Close | M | all shipped M4 tickets (including 436-438) | NFR-SC20, NFR-P29, NFR-P03, FR-M75, TB-18 |

**Goal:** prove that M4 broke nothing.
**Steps:**
- Re-run the load-test gates on CPU and the T4.
- Compare throughput and p50 TTFT/TPOT with M3 (at most 5% loss).
- Run the PRD 17.9 checks: CI green on Tier 1/2, sanitizers, the accuracy gate, and the toolchain/Kaggle image re-check (NFR-SC33, NFR-SC35).
- Run the small lm-eval task set through `local-completions` (FR-M75, TB-18).

**Done when:** the load-test script passes, `tools/compare_release.py --base m3` shows ≤ 5% loss, and the lm-eval output is committed.
**Learn first:** none new. Quiz: "Which M4 features change output and so need the quality gate?"

### ULIE-435b: M4 write-up and sign-off
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| Close | S | 435a | NFR-P03 |

**Goal:** close the milestone.
**Steps:**
- Write up what did not work and which Shoulds slipped, with reasons. Then get owner sign-off.

**Done when:** the write-up is committed after owner approval.
**Learn first:** none.

## 8. M5: Production and breadth (v1.0)
**Goal:** v1.0 release: tar/zip and Docker images, published results on NVIDIA and AMD, dated compatibility matrix.
**Versions:** v0.15 = 501-511 (worker mode, Windows); v0.16 = 512-517 (AMD MI300X); v0.17 = 518-522 (headline runs); v1.0 = 523-535 (deploy examples, release hardening, traceability).
**Hardware:** rented MI300X in three sessions (513; 514 re-run + 515 + 516; 517), started by `tools/rent/mi300x_run.sh`, about 15-20 h at $2.39/h; RTX 4090/L4; about 5 h H100 (521). **Cost:** ~$50-85.
**Gate:** M4 exit criteria pass.
**Size:** 43 tickets (6 L, 36 M, 1 S): about 48.5 days, or 41.5 days without the Could tickets (522, 529a, 529b, 530a, 530b, 531).
**Notes:** FR-G20 and BC-06 are Removed rows; tickets use BC-23 and AR-14 instead. The MI300X suite run (513, 514) is Must and may not slip.

### ULIE-501: Choose the worker-mode IPC transport
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.1 Worker mode | M | M4 closed | NFR-R25, AR-20 |

**Goal:** close PRD open point 15 (libzmq or our own framing) with a written decision before any IPC code exists.
**Steps:**
- List the message types that cross `EngineChannel`: submit, token stream, cancel, stats and errors.
- Compare libzmq with length-prefixed frames over a socketpair (Linux) or a named pipe (Windows). Look at dependencies, licence (ADR-0022), Windows support and copy cost.
- Write a tiny throwaway spike under `spikes/ipc/` that sends 1M small frames each way and times the round trip.
- Record the choice as the next free decision number (D23 or later) or as an ADR-0012 addendum, marked "pending owner review" like D8-D21.

**Done when:** `spikes/ipc/README.md` gives the spike command and its output, and that decision (or the ADR-0012 addendum) quotes those numbers.
**Learn first:** why serving engines split the API process from the engine-core process, and what a framing protocol is. Quiz: (1) What happens to a half-written frame when the writer is killed? (2) Why does a stream socket need length prefixes? (3) Why is shared-memory transport overkill for token ids? Notes: `docs/research/landscape/engines/vllm.md` (engine-core process split) and `engines/triton-inference-server.md`.

### ULIE-502: Version the engine request API and share one contract test suite
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.1 | M | 501 | AR-20 |

**Goal:** submit, stream, cancel and stats carry an `api_version`, and one test suite runs against any `EngineChannel` implementation.
**Steps:**
- Add `api_version` to the `EngineChannel` messages, plus a handshake check.
- Turn the current in-process channel tests into a typed GoogleTest suite with the channel type as the parameter.
- Add negative cases: version mismatch, cancel after finish, and a stream read after close.

**Done when:** `ctest -R engine_channel_contract` passes for `InProcessChannel`, and its version-mismatch case passes by checking for the named error.
**Learn first:** API versioning and typed or parameterised tests. Quiz: (1) Why does the version check go in a handshake and not in every message? (2) What does a typed test suite buy you over copying the tests? No landscape note.

### ULIE-503a: IPC frame codec with a fuzz target
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.1 | M | 502 | AR-20, NFR-R25 |

**Goal:** a strict frame encoder and decoder that runs on both platforms, tested before any socket code exists.
**Steps:**
- Write the frame codec: a header with type, request id and length, then the payload. Add strict bounds checks and a configured maximum length.
- Add unit tests for truncated headers, an oversize length, an unknown type and a zero-length payload.
- Add a libFuzzer target for the decoder and a CI job that runs it for 10 minutes.

**Done when:** `ctest -R ipc_codec` passes, and the `fuzz-ipc-codec` CI job runs 10 minutes with no crash.
**Learn first:** framing and defensive parsing. Quiz: (1) Why must the decoder reject a length above the configured maximum before it allocates? (2) What does a fuzzer find that unit tests miss? No landscape note.

### ULIE-503b: Build `IpcChannel` on Linux
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.1 | M | 503a | AR-20, NFR-R25 |

**Goal:** a second `EngineChannel` implementation that passes the same contract suite across a process boundary.
**Steps:**
- Add one reader thread per side that maps frames to the existing queues and token streams.
- Handle partial reads and writes.
- Treat EOF or a short read as channel death, and surface it as one error.
- Run the contract suite over a socketpair between two processes.

**Done when:** `ctest -R engine_channel_contract` passes for both `InProcessChannel` and `IpcChannel`, including a new "peer closed mid-frame" case.
**Learn first:** blocking or poll-based socket I/O and partial reads. Quiz: (1) Why can `read()` return fewer bytes than asked for? (2) Why does one reader thread per side keep the ordering simple? No landscape note.

### ULIE-504: Add a worker process entrypoint, spawned with parent-death protection
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.1 | L | 503b | NFR-R25, NFR-R26, FR-A41 |

**Goal:** the front process starts an engine worker that owns the device and dies when the front dies.
**Steps:**
- Add a hidden `ulie worker` subcommand that loads the model and serves `IpcChannel`.
- Spawn it from a long-lived thread with `PR_SET_PDEATHSIG(SIGKILL)`, and check `getppid()` right after the prctl call.
- Make the worker exit on channel EOF.
- Make worker mode the default, and keep `--single-process` for debugging (FR-A41).

**Done when:** `ctest -R worker_spawn_linux` passes. In that test, `ulie serve --model <qwen3-0.6b>` on CPU answers a chat request through the worker. `ctest -R worker_orphan_linux` also passes: after `kill -9 <front>`, `pgrep -f "ulie worker"` finds nothing within 5 s.
**Learn first:** fork/exec, process groups, and why PDEATHSIG fires when the spawning thread dies, not the process. Quiz: (1) Why must the spawning thread be long-lived? (2) What race does the `getppid()` check close? No landscape note.

### ULIE-505a: Supervisor with restart, health, ready and 503
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.1 | M | 504 | NFR-R25, NFR-M09 |

**Goal:** when the worker dies, the front stays up, keeps `/health` at 200, returns 503 with `Retry-After` to new requests, and restarts the worker with backoff.
**Steps:**
- Add a supervisor state machine with the states starting, ready, restarting and stopped.
- Wire `/ready` to the state: false while restarting. `/health` stays 200 (NFR-M09).
- Return 503 with `Retry-After` while the state is not ready.
- Restart with exponential backoff, and add the `ulie_worker_restarts_total` counter.

**Done when:** `ctest -R worker_supervisor` passes. In that test, a CPU integration test kills the worker while idle. New requests get 503 until ready, `/health` stays 200 throughout, `/ready` goes false then true, and the counter reads 1.
**Learn first:** supervisor trees and exponential backoff. Quiz: (1) Why keep `/health` at 200 but `/ready` false? (2) Why add backoff before restarting at all? Note: `docs/research/landscape/engines/ray-serve.md` (replica health and restart).

### ULIE-505b: Fail in-flight requests cleanly on worker death
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.1 | M | 505a | NFR-R25, UC-15 |

**Goal:** every request that is open when the worker dies ends cleanly, and none hangs.
**Steps:**
- On worker death, end every open SSE stream with an `error` event.
- Fail non-streamed requests with the OpenAI error envelope.
- Free the front-side request state, so no stream waits forever.

**Done when:** `ctest -R worker_kill_midstream` passes. In that test, a CPU test kills the worker during a stream. The client gets an SSE `error` event within 1 s, a parallel non-streamed request gets the error envelope, and the next request after ready succeeds.
**Learn first:** request lifetimes across a process boundary. Quiz: (1) Why must the front, not the worker, own the client connection? No landscape note.

### ULIE-506: Crash-loop breaker and `load_failed` in worker mode
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.1 | M | 505b | NFR-R27, NFR-R28 |

**Goal:** more than 3 restarts in 5 minutes stops restarting, and a model that fails to load reports `load_failed` without a restart loop.
**Steps:**
- Add a sliding-window restart counter to the supervisor.
- When the breaker trips: log the error, keep `/ready` false and exit non-zero.
- Add a worker exit code for load failure that the supervisor never restarts.
- Add a fault-injection flag that crashes the worker on start.

**Done when:** `ctest -R worker_crash_loop` passes: a crash on every start leads to a non-zero exit after the 4th crash. `ctest -R worker_load_failed` also passes: a corrupted safetensors file gives one `load_failed` log line and no restart.
**Learn first:** circuit breakers. Quiz: (1) Why hand control to an outside supervisor instead of retrying forever? (2) Why is a load failure different from a crash? No landscape note.

### ULIE-507: Worker-mode fault tests on GPU (Kaggle T4)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.1 | M | 506 | NFR-R25, NFR-R26, UC-15 |

**Goal:** prove the PRD 17.8 #2 checks on a real GPU.
**Steps:**
- Write `tools/fault/worker_kill.sh`. It kills the worker with `kill -9` under 10-user load and records the 503s, the restart time and the errors.
- Kill the front with `kill -9`, then poll `nvidia-smi --query-compute-apps` until the VRAM is freed.
- Repeat both 5 times.
- Commit the logs under `results/v0.15/worker-fault/`.

**Done when:** `tools/fault/worker_kill.sh` on the Kaggle T4 shows VRAM freed within 5 s in 5/5 runs, and the front up with 503 then ready in 5/5 runs. The log is committed.
**Learn first:** what holds device memory after a process dies, and why the driver frees it on process exit. Quiz: (1) Why can a zombie or orphaned process keep VRAM? (2) What does `nvidia-smi --query-compute-apps` show? No landscape note.

### ULIE-508: Measure and publish IPC cost per token
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.1 | M | 507 | NFR-R29, NFR-P01 |

**Goal:** single-process and worker mode are compared under the benchmark protocol, and the IPC cost per token is published.
**Steps:**
- Run `ulie bench` at 1 and 64 users in both modes on REF-T (Kaggle) and on CPU, with the same settings.
- Compute the TPOT difference and the per-token IPC overhead.
- If the overhead is above about 1% of TPOT, profile it and try frame batching once.
- Write the result into the v0.15 write-up, misses included.

**Done when:** `results/v0.15/ipc-cost/*.json` and `environment.json` are committed, the accuracy gate passes, and the write-up table shows both modes.
**Learn first:** batching small messages and measuring overhead against noise. Quiz: (1) Why compare medians over repeated runs? (2) At 64 users, which grows faster: frames per step or bytes per frame? No landscape note.

### ULIE-509a: Named-pipe transport for `IpcChannel` on Windows
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.2 Windows | M | 506 | NFR-R25 |

**Goal:** the contract suite passes on the Windows CPU build over a named pipe.
**Steps:**
- Add a Windows transport behind the same codec (503a).
- Handle overlapped or blocking reads, and treat a broken pipe as channel death.
- Run the contract suite in the Windows CI job.

**Done when:** in the `windows-x64-cpu` CI job, `ctest -R engine_channel_contract` passes for both channels.
**Learn first:** named pipes compared with Unix sockets. Quiz: (1) What does `ERROR_BROKEN_PIPE` mean for the reader? No landscape note.

### ULIE-509b: Windows worker spawn in a Job Object
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.2 | M | 509a | NFR-R25, NFR-R26 |

**Goal:** worker mode works on Windows, and no worker outlives the front.
**Steps:**
- Spawn the worker with `CreateProcess` inside a Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
- Run the supervisor tests (505a, 505b and 506) on Windows.
- Add a test that kills the front and then checks for leftover workers.

**Done when:** in the `windows-x64-cpu` CI job, `ctest -R "worker_(supervisor|kill_midstream|orphan_windows)"` passes. The orphan test checks that `tasklist` shows no `ulie.exe` worker within 5 s.
**Learn first:** the Windows process model and Job Objects. Quiz: (1) Why does Windows have no PDEATHSIG? (2) What closes the job handle when the front crashes? No landscape note.

### ULIE-510: Graceful Ctrl-C shutdown on Windows
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.2 | M | 509b | NFR-R32 |

**Goal:** Ctrl-C and window close on Windows drain like SIGTERM on Linux.
**Steps:**
- Register `SetConsoleCtrlHandler` and map the events to the existing drain path (NFR-R30 timeout).
- Make the handler only set a flag and wake the main thread, with no heavy work inside it.
- Add a CI test that sends `GenerateConsoleCtrlEvent` during a request.
- Test window close by hand once and record the result. The research left it unverified.

**Done when:** `ctest -R windows_ctrl_c_drain` passes in the `windows-x64-cpu` job: the in-flight request finishes and the process exits 0 within the drain timeout. The manual window-close result is in the v0.15 write-up.
**Learn first:** async-signal safety and console control events. Quiz: (1) Why must a handler not take locks? (2) What is different about `CTRL_CLOSE_EVENT`? No landscape note.

### ULIE-511: Windows + CUDA build job in CI
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.2 | M | M4 closed | NFR-SC29 |

**Goal:** the CUDA backend compiles on Windows with MSVC and CUDA 13.x in CI. It is not GPU-tested (Tier 2).
**Steps:**
- Add a CMake preset `windows-cuda`.
- Install the CUDA toolkit in the Actions runner, pinned by version and hash.
- Fix MSVC-only build breaks (warnings as errors, `__restrict` and so on).
- Upload the archive as a CI artefact.

**Done when:** the `windows-x64-cuda-build` job is green on push. In that job, `ulie.exe info --json` exits 0 on the runner (CPU path) and prints the CUDA build line.
**Learn first:** the nvcc host compiler and MSVC differences. Quiz: (1) Why can code that builds with gcc+nvcc fail with MSVC+nvcc? (2) Why is "built, not GPU-tested" stated in the tier? Note: `engines/llama-cpp.md` (multi-platform builds).

### ULIE-512: AMD preparation in CI before paying for the MI300X
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.3 AMD | M | M4 closed | NFR-SC30, BC-23, NFR-SC35 |

**Goal:** the full HIP test binary builds for gfx942 in CI, and a one-command RunPod script exists, so paid time is only for running.
**Steps:**
- Re-check the ROCm, hipcc and RunPod MI300X facts and prices. Record the date.
- Extend the compile-only ROCm job to build all test and bench binaries plus the ROCm image.
- Write `tools/rent/mi300x_run.sh`. It pulls the image, runs the suite, collects `results/` and prints the cost. Add `--only <test-regex>` for re-runs.
- Dry-run the script on CPU with a fake device.

**Done when:** the ROCm CI job builds `ulie` plus the tests for gfx942, and `tools/rent/mi300x_run.sh --dry-run` exits 0 locally.
**Learn first:** MI300X/CDNA3 basics: wave64, LDS, HBM3 bandwidth, and HIP compared with CUDA. Quiz: (1) What breaks if code assumes a warp of 32? (2) Why is MI300X decode for a 1.5B model launch-bound and not bandwidth-bound? Notes: `engines/lmdeploy.md` and `techniques/paged-attention.md` (ROCm sections).

### ULIE-513: MI300X session 1: op grid, golden outputs and device detection
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.3 | L | 512 | BC-23, NFR-SC30, UC-21, BC-07, BC-09 |

**Goal:** the full suite runs on gfx942. Op tests and golden outputs must match the CPU reference within tolerance. Device detection and `ulie info` are checked on real AMD hardware.
**Steps:**
- Rent the MI300X, run `mi300x_run.sh` and stop the pod as soon as it finishes.
- Run `ulie info --json` on the pod. Check the HIP `DeviceCaps` against `rocminfo` (BC-07) and the per-device verdict (BC-09).
- Commit the run log, the failures, the `ulie info` output and the cost under `results/v0.16/mi300x/`.
- Sort every failure into one list: wave64, numerics or toolchain.

**Done when:** the run log and the `ulie info` snapshot are committed. Either every kernel grid and golden test passes, or the failure list exists for 514. The recorded cost is ≤ about $10 (about 4 h).
**Learn first:** tolerance-based comparison for FP16 and BF16. Quiz: (1) Why compare against the CPU twin and not against the CUDA output? (2) What does a uniform tiny error suggest, and what does an error at one lane position suggest? No extra note.

### ULIE-514: Fix HIP failures and check that nothing above the ops layer changed
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.3 | M | 513 | BC-23, AR-14, UC-21 |

**Goal:** the failures from 513 are fixed, and a CI check proves the HIP work touched only `src/backends/`, `src/kernels/` and build files.
**Steps:**
- Fix the failures, and add a CPU-twin case for each one where possible.
- Re-run only the failed tests in rental session 2 (`mi300x_run.sh --only`, ≤ 1 h).
- Add the `tools/ci/check_backend_add_only.sh` diff check against the M4 tag. Build files are allowed (AR-14).
- Time box: if the fixes need more than 2 days, split them into one ticket per failure class.

**Done when:** the session 2 re-run log shows 0 failures, and `tools/ci/check_backend_add_only.sh v<M4-tag>` passes in CI.
**Learn first:** layered backend design (layer 1 device, layer 2 ops registry). Quiz: (1) Why is "no change above the ops layer" the real test of hardware-agnostic design? No note.

### ULIE-515: HIP sticky-error check and ROCTx trace
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.3 | M | 514 | NFR-R41, NFR-M15 |

**Goal:** record whether a HIP `illegal_address` leaves the context usable, and show the ROCTx ranges in `rocprofv3`. This runs in rental session 2.
**Steps:**
- Run the existing fault-injection flag on the MI300X, and record the HIP error codes after the fault.
- Confirm that ULIE still fails fast (sticky handling unchanged).
- Capture a `rocprofv3` marker trace with the `schedule`, `prefill`, `decode` and `sample` ranges.

**Done when:** `results/v0.16/mi300x/hip_sticky.log` (error codes and the process exit code) and the trace file plus a screenshot are committed. The AMD write-up states the result.
**Learn first:** sticky and non-sticky GPU errors. Quiz: (1) Why treat HIP errors as sticky even if the test shows they recover? No note.

### ULIE-516: ROCm image, MI300X smoke test and AMD metrics exporter
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.3 | M | 514 | DP-24, DP-33, NFR-M18 |

**Goal:** the ROCm image runs on the MI300X pod with `--device /dev/kfd --device /dev/dri`, and the AMD Device Metrics Exporter feeds the Grafana compose. This runs in rental session 2.
**Steps:**
- Smoke-test the image: start, chat request, `/metrics`. Confirm the 514 re-run ran inside this image (DP-24).
- Check the exporter's metric names and add the device panels.
- Test a start without the devices passed: it must exit non-zero with a one-line diagnostic.

**Done when:** the smoke-test log and a dashboard screenshot are committed under `results/v0.16/mi300x/`, and the CI job builds the image tag `1.0.0-rc-rocm`.
**Learn first:** device passthrough for ROCm containers. Quiz: (1) What do `/dev/kfd` and `/dev/dri` each provide? No note.

### ULIE-517: AMD numbers on REF-A
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.3 | M | 515, 516 | NFR-P21, NFR-P01 |

**Goal:** publish decode % of roofline, TTFT/TPOT and throughput at 64 users against vLLM-ROCm, using the REF-L tests. This runs in rental session 3.
**Steps:**
- Run the pinned vLLM-ROCm baseline and `ulie bench` in the same session.
- Pass the accuracy gate.
- Explain misses from profiles. Do not tune them away.

**Done when:** `results/v0.16/ref-a/*.json` and `environment.json` are committed, and the AMD write-up table exists.
**Learn first:** why batch-1 decode on a 1.5B model is launch-bound on MI300X. Quiz: (1) At 5.3 TB/s, how long does reading 3.09 GB take? Notes: `engines/vllm.md` and `engines/lmdeploy.md`.

### ULIE-518: Find and fix the single-stream roofline gap on REF-T
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.4 Headline | L | M4 closed | NFR-P07 |

**Goal:** on the free Kaggle T4, find where batch-1 decode loses bandwidth and fix the largest cause.
**Steps:**
- Run Nsight Systems and Nsight Compute on decode. Rank the time per kernel and per gap.
- Compare the achieved bytes/s per kernel with the measured peak.
- Fix the top item only, for example launch gaps, a GEMV shape or the graph path. If the fix needs more than 2 days, stop and open a follow-up ticket.
- Re-measure.

**Done when:** a before/after `ulie bench tg` pair on REF-T is committed with `environment.json`, the Nsight reports are committed, and the roofline chart shows both % values.
**Learn first:** roofline for memory-bound decode. Quiz: (1) Why does the GEMV in decode read every weight once per token? (2) How do launch gaps show up on a roofline? Notes: `techniques/cuda-graphs.md`, `techniques/flash-attention.md` and `techniques/paged-attention.md`.

### ULIE-519: Headline single-stream run on REF-L (L4)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.4 | M | 518 | NFR-P07, NFR-P01 |

**Goal:** publish batch-1 decode as % of the measured roofline on REF-T and REF-L, marked met or missed with the reason.
**Steps:**
- Rent the L4.
- Run the bandwidth probe and `ulie bench tg` by the protocol.
- Pass the accuracy gate.
- Write met or missed for each config.

**Done when:** `results/v0.17/ref-l/single-stream.json` is committed with `environment.json`, and the write-up states ≥ 70% met or not, per config (REF-T and REF-L).
**Learn first:** measured roofline compared with the spec roofline. Quiz: (1) Why use measured bandwidth as the 100% line? No extra note.

### ULIE-520: Throughput against tuned vLLM at 64 users
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.4 | M | 519 | NFR-P14, NFR-P01 |

**Goal:** publish ULIE against tuned vLLM at 64 users on REF-L (headline) and REF-T, with the gap explained from profiles.
**Steps:**
- Run pinned `vllm bench serve` against both engines in the same session on the L4, then on the Kaggle T4.
- Profile both engines at steady state.
- Write the gap explanation, for example scheduler overhead, kernels or graphs.

**Done when:** `results/v0.17/{ref-l,ref-t}/vs-vllm-64u/*.json` for both engines are committed with `environment.json`. The report shows % of vLLM, with ≥ 50% (the Should target) marked met or missed.
**Learn first:** continuous batching throughput limits. Quiz: (1) Why does throughput saturate when the batch becomes compute-bound? Notes: `engines/vllm.md` and `techniques/continuous-batching.md`.

### ULIE-521: Final H100 headline runs (~5 h)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.4 | M | 520 | NFR-P14, NFR-P01 |

**Goal:** one short, fully scripted H100 session repeats the headline runs, so the final report covers a current data-centre GPU.
**Steps:**
- Script the whole session first (`tools/rent/h100_run.sh`) and rehearse it on the L4.
- Rent the H100 and run the script.
- Commit the results and stop the pod.

**Done when:** `results/v0.17/h100/` is committed with `environment.json`, and the recorded H100 time is ≤ 5 h.
**Learn first:** Hopper features ULIE does not use yet (FP8, TMA), and why they are out of scope for v1.0. Quiz: (1) Which ULIE kernels gain from HBM3 alone? Note: `engines/tensorrt-llm.md`.

### ULIE-522: TensorRT-LLM ceiling on the L4 (Could)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.4 | M | 520 | NFR-P16 |

**Goal:** run TensorRT-LLM once under the same protocol as an NVIDIA ceiling, labelled per engine.
**Steps:**
- Pin the TensorRT-LLM version and build the engine for Qwen2.5-1.5B.
- Run the same client and number of users as 520.
- Record the build steps and the time they took.

**Done when:** a TRT-LLM results JSON is committed with `environment.json`, and the report shows the ceiling row.
**Learn first:** ahead-of-time engine builds compared with JIT runtimes. Quiz: (1) Why is TRT-LLM a ceiling and not a fair peer? Note: `engines/tensorrt-llm.md`.

### ULIE-523: Two replicas behind nginx, with per-replica prefix cache docs
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.6 Replicas | M | M4 closed | NFR-SC24, NFR-SC25 |

**Goal:** prove that replicas share no state and survive one stopping, and document the per-replica prefix cache.
**Steps:**
- Write `deploy/compose/replicas.yml` with 2 CPU replicas and nginx round-robin with health checks.
- Add a test that stops one replica under load: no failed requests after drain.
- Measure the prefix-cache hit rate with 1 replica and with 2.
- Write the docs.

**Done when:** `tools/deploy/replicas_test.sh` exits 0 with 0 failed requests, and the hit-rate comparison is in the docs.
**Learn first:** stateless scaling and cache-aware routing. Quiz: (1) Why does round-robin lower the prefix hit rate? Notes: `techniques/prefix-caching.md` and `engines/ray-serve.md`.

### ULIE-524: Kubernetes example manifests
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.6 | M | 523 | DP-38, DP-42 |

**Goal:** `deploy/k8s/` holds a Deployment, Service, ConfigMap and Secret with the probes and grace period set, plus a documented GPU variant.
**Steps:**
- Write the manifests with a startup probe on `/health` long enough for model load, liveness on `/health` and readiness on `/ready`.
- Set `terminationGracePeriodSeconds` (30) above `drain_timeout` (25).
- Write the GPU variant (`nvidia.com/gpu: 1`), marked untested.

**Done when:** `kubectl apply --dry-run=server -f deploy/k8s/` passes on a kind cluster. The probe and grace-period behaviour is tested in 525.
**Learn first:** Kubernetes probes and pod termination. Quiz: (1) Why must the grace period exceed the drain timeout? (2) Why use a startup probe for slow model loads? Note: `engines/kserve.md`.

### ULIE-525: kind test with 2 replicas and the install recipe
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.6 | M | 524 | DP-39, DP-40, DP-41, DP-43, DP-62 |

**Goal:** a script run on kind proves readiness after load, drain on delete, liveness restart and traffic reaching both replicas. The same script is the README recipe.
**Steps:**
- Write `tools/deploy/kind_test.sh`: create the cluster, load the CPU image, apply, and wait for Ready.
- Check that a pod is Ready only after load (DP-39).
- Send load, delete one pod and check that no in-flight request fails (DP-40). Check that both replicas served traffic (DP-43).
- Freeze one front with `kill -STOP`, then check that liveness fails and the pod restarts (DP-39). Killing only the worker keeps `/health` at 200 by design (NFR-M09).
- Run the script as a CI job or commit its log. Link it from the install page (DP-62).

**Done when:** `tools/deploy/kind_test.sh` exits 0, and either its log is committed or the CI job is green.
**Learn first:** kind and image loading. Quiz: (1) Why does Ready stay false during model load? (2) Why does killing the worker not trigger a liveness restart? No note.

### ULIE-526: Deprecation warnings and config schema upgrade
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.5 Release | M | M4 closed | NFR-LG22, DP-15, DP-50 |

**Goal:** deprecated keys, flags and env vars log one `warn` that names the replacement. Older config files with a lower `version:` upgrade step by step with one warning.
**Steps:**
- Add a deprecated-field table to the config schema.
- Write one warning per deprecated key at start.
- Add a v1 to v2 upgrader (a test-only v2 if needed).
- Add tests.

**Done when:** `ctest -R config_deprecation` and `ctest -R config_upgrade` pass.
**Learn first:** SemVer and the three-stage deprecation rule. Quiz: (1) Which change forces a MAJOR bump? No note.

### ULIE-527a: Release workflow: archive matrix and pinned build image
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.5 | L | 511, 512, 516 | DP-08, DP-17, DP-59 |

**Goal:** a tag-triggered workflow builds every archive and image from a build image pinned by digest.
**Steps:**
- Write a release workflow matrix for Linux x64 CPU/CUDA, Linux arm64 CPU, macOS arm64, Windows CPU/CUDA and ROCm.
- Name the files `ulie-<ver>-<os>-<arch>-<backend>` (DP-08).
- Pin the build images by digest (DP-59).
- Add the Tier 2 and "no performance claims" text to the release notes template (DP-17).
- Add a release-script test that checks names and contents.

**Done when:** pushing the pre-release tag `v1.0.0-rc.1` produces every archive and image, and `ctest -R release_names` (or `tools/release/check_names.sh`) passes on the output.
**Learn first:** CI matrices and digest pinning. Quiz: (1) Why is a tag like `:latest` not reproducible? No note.

### ULIE-527b: Install tests and reproducible rebuild
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.5 | M | 527a | DP-17, DP-59, DP-70 |

**Goal:** every archive installs without admin on a clean runner, and rebuilding a tag gives the same toolchain and, on CPU, the same bytes.
**Steps:**
- Install-test each archive without admin on clean runners, using the same smoke test as its CI job.
- Set `SOURCE_DATE_EPOCH` and `-ffile-prefix-map`.
- Rebuild one tag twice and compare the CPU archive hashes and the `ulie info` toolchain lines.

**Done when:** the install smoke tests pass for every archive in CI. `tools/release/rebuild_compare.sh v1.0.0-rc.1` shows identical CPU archive hashes and matching toolchain lines.
**Learn first:** reproducible builds. Quiz: (1) What leaks timestamps and paths into a binary? (2) Why is bit-identical CUDA not a goal? No note.

### ULIE-528: Release SBOM and attestations
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.5 | M | 527a | NFR-S28, NFR-S29 |

**Goal:** every release artefact carries an SBOM and a GitHub attestation (if the repo is public).
**Steps:**
- Add `actions/attest-build-provenance` (pinned by SHA) to the release workflow.
- Attach the SPDX and CycloneDX SBOM to each release (NFR-S28).
- Document the verify command.

**Done when:** `gh attestation verify ulie-1.0.0-rc.1-linux-x64-cpu.tar.gz --repo <owner>/tinyserve` passes, and the release page lists the SBOM files. If the repo is private, the NFR-S29 slip goes in the 534b slip table with its reason.
**Learn first:** SLSA Build L2 and provenance. Quiz: (1) What does an attestation prove, and what does it not prove? No note.

### ULIE-529a: Built-in TLS build flag (Could)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.5 | M | M4 closed | NFR-S17 |

**Goal:** an opt-in build with built-in TLS. The default build has no TLS.
**Steps:**
- Add a `ULIE_WITH_TLS` CMake option using cpp-httplib + OpenSSL, off by default.
- Add a self-signed certificate test.
- Check that the default build has no OpenSSL link.

**Done when:** `ctest -R tls_selfsigned` passes in the TLS build, and the default-build CI job passes a no-OpenSSL link check.
**Learn first:** TLS at a proxy compared with TLS in the process. Quiz: (1) Why is TLS off by default? No note.

### ULIE-529b: Model-file validator in a child process (Could)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.5 | M | 504 | NFR-S06 |

**Goal:** optional model-file validation in a short-lived child process, so a parser crash cannot take down a running server.
**Steps:**
- Add `--validate-in-child`, which first runs the strict parser in a child process, reusing the 504 spawn code.
- Add a crash-injection hook to the validator.

**Done when:** `ctest -R child_validator` passes: a crash-injected validator gives a clean load error and the server stays up.
**Learn first:** crash isolation. Quiz: (1) What does a child process protect against that a try/catch cannot? No note.

### ULIE-530a: MoE router extras: shared experts, dense first layers, scaling (Could)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.7 Could | M | M4 closed (FR-M08 MoE op) | FR-M09 |

**Goal:** support shared experts, dense first layers and `routed_scaling_factor`.
**Steps:**
- Generate a tiny random checkpoint for each option with `tools/`.
- Extend the config normaliser and the router.
- Add golden tests against HF.

**Done when:** `ctest -R "moe_router_golden_(shared|dense_first|scaling)"` passes.
**Learn first:** MoE routing variants. Quiz: (1) Why do some models keep the first layers dense? Note: `techniques/moe-inference.md`.

### ULIE-530b: MoE router extras: sigmoid with bias and group limits (Could)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.7 | M | 530a | FR-M09 |

**Goal:** support sigmoid scoring with bias (`noaux_tc`) and group limits.
**Steps:**
- Generate the tiny checkpoints.
- Extend the router.
- Add golden tests against HF.

**Done when:** `ctest -R "moe_router_golden_(noaux_tc|group_limit)"` passes.
**Learn first:** load balancing without an auxiliary loss. Quiz: (1) What does the bias in `noaux_tc` replace? Note: `techniques/moe-inference.md`.

### ULIE-531: Grouped-GEMM MoE kernel (Could)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.7 | L | 530b | FR-M10 |

**Goal:** a grouped-GEMM path behind the same MoE op, faster than the naive per-expert loop.
**Steps:**
- Sort tokens by expert.
- Use the cuBLAS grouped GEMM API. Writing our own kernel is out of scope for this ticket.
- Add a CPU-twin test grid, and report the speed against the naive path.

**Done when:** the same MoE golden test passes on the T4 with the grouped path on, and a speed table is committed under `results/`.
**Learn first:** token permutation and grouped GEMM. Quiz: (1) Why is a per-expert loop slow at small batch? Notes: `techniques/moe-inference.md` and `techniques/expert-parallelism.md`.

### ULIE-532: Publish the dated compatibility matrix and model table
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.2 | M | 509b, 511, 514, 519, 525, 527b | BC-25, FR-M42, TB-20 |

**Goal:** a script builds `docs/support-matrix.md` and the model compatibility table from CI and `results/`. Every cell is tested, untested or out of scope, with a link and a date.
**Steps:**
- Write `tools/matrix/build.py`, which reads the CI job ids and the results files.
- Make the script fail if any row has no link or a date older than the current milestone.
- Review it by hand.

**Done when:** `python tools/matrix/build.py --check` exits 0 and the generated file is committed.
**Learn first:** why "supported" must mean "has a passing test". Quiz: (1) What makes a row stale? No note.

### ULIE-533a: Release gates: sanitizers and soak
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.8 Traceability | M | 527b | NFR-R35, NFR-R36, NFR-R37 |

**Goal:** the release candidate is clean under the sanitizers and passes the 1-hour soak.
**Steps:**
- Run the host sanitizer job (ASan, LSan, UBSan) on the full CPU suite.
- Run `compute-sanitizer` (leak check and memcheck) on the GPU suite on the Kaggle T4.
- Run the 1-hour soak on CPU and on the T4.

**Done when:** the sanitizer jobs show zero reports, the soak shows < 1% growth in RSS, device memory and KV blocks, and the logs are committed under `results/v1.0/gates/`.
**Learn first:** what each sanitizer catches. Quiz: (1) Why measure growth only after warm-up? No note.

### ULIE-533b: Release gates: load gates, regression budget, OSV and toolchain
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.8 | M | 533a, 532 | NFR-SC20, NFR-P29, NFR-S27, NFR-SC35 |

**Goal:** every remaining release gate passes on the release candidate, and one script runs them all.
**Steps:**
- Run the load-test gates on CPU and the T4.
- Compare the REF-T and REF-L headline configs with the M4 release (median of 3). Reuse the 519 and 520 runs only if they used this RC build. Otherwise rent the L4 for about 1 h.
- Run OSV-Scanner on the SBOM, lockfiles and images, and re-check the toolchain facts.
- Write `tools/release/gates.sh`, which checks every gate result.

**Done when:** `tools/release/gates.sh v1.0.0-rc.N` exits 0, and the gate report is committed under `results/v1.0/`.
**Learn first:** regression budgets. Quiz: (1) Why compare against the previous release and not the best-ever run? No note.

### ULIE-534a: Traceability collector and requirement tags
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.8 | L | 533b | BC-25; all Must rows (PRD 17.8 #9) |

**Goal:** a script maps every Must in the PRD and nfr.md to a passing test or a results file.
**Steps:**
- Extend `tools/check_traceability.py` (from ULIE-139) with `--must --report`. It extracts the requirement IDs and priorities from `docs/prd/` and `docs/nfr.md`. It skips "Removed" rows.
- Map the IDs to test names using a `// REQ: ID` tag in the tests, or to results files.
- Add the missing tags across the test tree.

**Done when:** `python tools/check_traceability.py --must --report` runs and writes the unmapped list to `results/v1.0/trace.md`.
**Learn first:** requirements traceability. Quiz: (1) Why is a report acceptable evidence for a performance Must? No note.

### ULIE-534b: Close the traceability gaps and write the slip table
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.8 | M | 534a, 528 | All Must rows (PRD 17.8 #9) |

**Goal:** zero unmapped Musts, and every slipped Should has a written reason.
**Steps:**
- Fix or test each unmapped Must. Any item that needs more than half a day gets its own ticket.
- Write the slipped-Should table (PRD 17.10), including the NFR-S29 status from 528.

**Done when:** `python tools/check_traceability.py --must` exits 0 with 0 unmapped Musts, and the slip table is in the write-up.
**Learn first:** none new.

### ULIE-535: v1.0 write-up, changelog and tag (owner)
| Epic | Size | Depends on | Requirements |
|---|---|---|---|
| E5.8 | S | 534b, 533b | DP-15 |

**Goal:** the v1.0 write-up, changelog entry and release tag, after owner sign-off.
**Steps:**
- Draft the write-up: problems, trade-offs, what did not work, and the numbers, misses included.
- Write the Keep a Changelog entry.
- The owner reviews and decides when to commit and tag.

**Done when:** the owner has signed off, `git tag -l v1.0.0` shows the tag, and `gh release view v1.0.0` lists every artefact from 527a.
**Learn first:** none new. Recap quiz across M5: worker mode, AMD and the headline numbers.

## 9. Coverage: every Must requirement → tickets
Built by script from the "Requirements" cell of every ticket, against every row marked Must in
`docs/prd/*.md` and [nfr.md](../nfr.md) (Removed rows skipped). 397 Must rows; 397 have at least one ticket; 0 gaps. A row
with several first milestones (for example "M2 (M5)") lists the tickets of every part. Ticket numbers
drop the `ULIE-` prefix. Rows marked † were added or raised to Must on 2026-11-26.

| Requirement | First milestone | Tickets |
|---|---|---|
| AR-01 | M1 | 104 |
| AR-02 | M1 | 104, 108 |
| AR-03 | M1 | 111a, 111b, 208, 322d, 404, 411a, 411b, 411c, 415, 416, 422a, 428a, 430a, 431b |
| AR-04 | M1 | 110, 408 |
| AR-05 | M1 (M2 on a real T4) | 127, 408 |
| AR-06 | M1 | 114a, 115 |
| AR-07 | M2 | 202, 211, 223 |
| AR-08 | M3 | 306, 311b, 436b |
| AR-09 | M3 | 303b, 310, 311, 314, 318b |
| AR-10 | M3 (M4) | 328, 433a, 433b |
| AR-11 | M2 | 230, 231 |
| AR-12 | M1 (M2 for the API) | 105, 114a, 114b, 233, 244 |
| AR-13 | M1 | 101 |
| AR-14 | M1 (M5) | 109, 514 |
| AR-15 | M2 | 224, 402a, 402b, 403 |
| AR-18 | M3 | 305, 311b |
| AR-21 | M1 (M3) | 109, 333b |
| AR-22 | M1 | 138, 136 |
| AR-23 | M1 | 112 |
| BC-01 | M1 | 109 |
| BC-03 | M1 | 104, 109 |
| BC-04 | M1 | 110, 130 |
| BC-05 | M2 | 220 |
| BC-07 | M1 (CPU), M2 (CUDA), M5 (HIP run) | 140, 203, 513 |
| BC-09 | M1 (CPU), M2 (GPU) | 130, 203, 513 |
| BC-10 | M1 | 130 |
| BC-12 | M2 | 201 |
| BC-13 | M1 (`cpu`, `auto`), M2 (`cuda:N`) | 127, 203 |
| BC-14 | M2, M3, M4 | 226, 408 |
| BC-15 | M2 | 225 |
| BC-16 | M1 (CPU), M2 (T4) | 127, 225 |
| BC-17 | M2 | 227 |
| BC-18 | M1 | 112, 113 |
| BC-19 | M1 | 113 |
| BC-21 | M2 | 204, 208, 220 |
| BC-22 | M2 | 202, 223 |
| BC-23 | M5 | 512, 513, 514 |
| BC-24 | M4 | 408, 413b, 430b, 434b |
| BC-25 | M1 (CPU rows), M2 (T4), M5 (all rows) | 142, 227, 532, 534a |
| DP-01 | M1 | 137 |
| DP-02 | M1 (CPU), M2 (CUDA, ROCm) | 101, 137, 201, 223 |
| DP-03 | M1 | 137 |
| DP-04 | M1 | 137 |
| DP-05 | M1 | 119b |
| DP-06 | M3 | 332d |
| DP-07 | M1 | 137 |
| DP-08 | M3 | 332e, 527a |
| DP-09 | M3 | 332d |
| DP-10 | M3 | 332d |
| DP-11 | M3 | 332d |
| DP-12 | M3 | 332d |
| DP-13 | M3 | 332d |
| DP-15 | M3 | 332e, 526, 535 |
| DP-16 | M1 | 101, 130 |
| DP-18 | M3 | 332d |
| DP-19 | M1 | 141 |
| DP-21 | M3 | 332d |
| DP-22 | M1 | 141 |
| DP-23 | M3 | 332f |
| DP-25 | M3 | 331d |
| DP-26 | M3 | 331d |
| DP-27 | M3 | 331d |
| DP-28 | M3 | 331d |
| DP-29 | M3 | 331d |
| DP-30 | M3 | 331d |
| DP-31 | M3 | 331d |
| DP-32 | M3 | 331d |
| DP-33 | M3 (M5) | 332f, 516 |
| DP-34 | M3 | 332f |
| DP-36 | M3 | 332e |
| DP-37 | M3 (M5) | 331d |
| DP-45 | M1 | 126a |
| DP-46 | M1 | 126a |
| DP-47 | M1 | 126b |
| DP-48 | M1 | 126b |
| DP-49 | M1 | 126a |
| DP-50 | M1 (M5) | 126b, 526 |
| DP-52 | M1 | 126c |
| DP-53 | M1 | 126c |
| DP-57 | M3 | 332e |
| DP-58 | M3 | 332f |
| DP-60 | M3 | 332e |
| DP-61 | M3 | 332e |
| DP-62 | M3 (M5) | 332f, 525 |
| DP-64 | M1 | 138 |
| DP-65 | M1 | 138 |
| DP-66 | M1 | 138 |
| DP-67 | M1 | 138 |
| DP-68 | M1 | 138 |
| DP-69 | M1 | 133a |
| FR-A01 | M2 | 229 |
| FR-A02 | M2 | 246, 252 |
| FR-A04 | M2 | 229, 230 |
| FR-A05 | M2 | 237 |
| FR-A06 | M2 | 237 |
| FR-A07 | M2 | 237 |
| FR-A08 | M2 | 232 |
| FR-A09 | M2 | 232 |
| FR-A10 | M2 | 232 |
| FR-A12 | M2 | 229 |
| FR-A15 | M2 | 233 |
| FR-A16 | M2 | 233 |
| FR-A17 | M2 | 236 |
| FR-A18 | M2 | 233 |
| FR-A19 | M2 | 233 |
| FR-A20 | M2 | 239 |
| FR-A21 | M2 | 239 |
| FR-A22 | M2 | 241 |
| FR-A25 | M2 (Qwen3), M4 (R1-Distill) | 240, 405 |
| FR-A26 † | M3 | 322c |
| FR-A29 | M2 | 245 |
| FR-A30 | M2 | 246 |
| FR-A31 | M2 | 246 |
| FR-A32 | M2 | 229 |
| FR-A33 | M2 | 246 |
| FR-A34 | M2 | 242 |
| FR-A35 | M2 | 242 |
| FR-A36 | M2 | 234 |
| FR-A37 | M2 | 243 |
| FR-A38 | M1 | 129 |
| FR-A40 | M1 | 134a |
| FR-A41 | M2 | 232, 504 |
| FR-A42 | M1 | 128, 129 |
| FR-D01 | M1 | 123 |
| FR-D02 | M1 | 124 |
| FR-D03 | M1 | 124 |
| FR-D04 | M1 (CPU), M2 (GPU) | 124, 216 |
| FR-D05 | M2 | 217 |
| FR-D06 | M1 | 125 |
| FR-D07 | M1 | 125 |
| FR-D08 | M2 | 237 |
| FR-D10 | M2 | 241 |
| FR-D15 † | M3 | 322b, 322c |
| FR-E01 | M3 | 305, 311, 311b, 318b |
| FR-E02 | M3 | 305, 311b |
| FR-E03 | M2 | 221 |
| FR-E04 | M1 (FP32), M2 (FP16), M3 (BF16) | 127, 209, 210, 214, 215, 225, 319b |
| FR-E05 | M2 | 221 |
| FR-E07 | M3 | 312, 318b, 319b, 321, 322d, 414a, 414b, 436c |
| FR-G01 | M1 | 110 |
| FR-G02 | M1 | 105, 111a, 111b, 113 |
| FR-G04 | M1 (CPU), M2 (CUDA) | 112, 209 |
| FR-G05 | M2 | 208, 210, 211, 212 |
| FR-G06 | M2 | 216, 217, 218 |
| FR-G07 | M2 | 213, 214, 215 |
| FR-G08 | M3 | 315, 318 |
| FR-G09 | M3 | 316, 319b |
| FR-G10 | M3 | 317 |
| FR-G14 | M4 | 411a, 411b, 411c, 413b |
| FR-G21 | M3 | 319 |
| FR-K01 | M3 | 303b, 314 |
| FR-K02 | M3 | 301, 302, 311, 314 |
| FR-K03 | M3 | 313 |
| FR-K04 | M3 | 303b |
| FR-K05 | M3 | 301, 321, 322a |
| FR-K06 | M3 | 320 |
| FR-K07 | M3 | 320, 437a |
| FR-K08 | M3 | 321 |
| FR-K09 | M3 | 302, 315 |
| FR-K10 | M1 (spec), M3 (PagedKV), M4 (SlidingKV) | 118b, 123, 302, 425a |
| FR-K11 | M4 | 410, 411a, 411b, 411c, 412 |
| FR-K19 † | M3 | 322a, 322d, 437b, 438a |
| FR-M01 | M1 | 111b, 121a |
| FR-M02 | M2 | 224 |
| FR-M03 | M4 | 402b |
| FR-M05 | M1 | 111b, 118a, 401 |
| FR-M06 | M1 | 111b, 118b, 122 |
| FR-M11 | M2 (M4) | 228, 405 |
| FR-M16 | M4 | 403, 434a, 434b |
| FR-M20 | M1 | 118b, 417b, 421a |
| FR-M21 | M1 | 118a, 401 |
| FR-M22 | M1 | 118a, 401 |
| FR-M24 | M1 | 121a |
| FR-M25 | M3 | 303, 328 |
| FR-M26 | M1 | 118c, 125 |
| FR-M30 | M1 | 115 |
| FR-M31 | M1 | 114a, 115 |
| FR-M32 | M1 | 118b |
| FR-M33 | M1 | 117 |
| FR-M34 | M1 | 116a |
| FR-M35 | M2 | 219 |
| FR-M39 | M2 | 226, 247 |
| FR-M40 | M1 | 108, 121a, 121b, 132, 402b, 421b |
| FR-M41 | M1 | 108, 122, 402b, 427b, 428b |
| FR-M42 | M2 | 227, 532 |
| FR-M43 | M2 | 227 |
| FR-M44 | M1 | 108, 118c |
| FR-M50 | M1 | 119a |
| FR-M51 | M1 | 120 |
| FR-M52 | M1 | 120 |
| FR-M53 | M1 | 119b, 120 |
| FR-M54 | M2 | 238 |
| FR-M60 | M2 | 235 |
| FR-M61 | M2 | 235 |
| FR-M70 | M1 | 105, 121b, 127 |
| FR-M71 | M2 | 220, 227 |
| FR-M72 | M2 (refusal), M3 (BF16 run) | 225, 319b |
| FR-M74 | M4 | 408, 429 |
| FR-M75 | M4 | 409, 412, 422b, 424, 430c, 435a |
| FR-M84 | M4 | 419 |
| FR-S01 | M3 | 306 |
| FR-S02 | M3 | 306 |
| FR-S03 | M3 | 306 |
| FR-S04 | M3 | 307, 312, 317 |
| FR-S05 | M3 | 308b, 312, 318b, 322b |
| FR-S06 | M3 | 308b |
| FR-S07 | M3 | 308 |
| FR-S08 | M3 | 308 |
| FR-S09 | M3 | 309 |
| FR-S10 | M3 | 309, 322b, 436b |
| FR-S11 | M3 | 306 |
| FR-S12 | M3 | 306, 323 |
| FR-S13 | M3 | 304, 310 |
| FR-S19 † | M3 | 322b |
| G-01 | M1 (CPU), M2 (NVIDIA), M5 (AMD) | 136 |
| G-02 | M1 (M4) | 136 |
| G-03 | M1 (M3) | 136 |
| G-04 | M2 (M3 serving numbers), M5 (published) | 256 |
| G-05 | M2 (M3 soak), M5 (worker mode) | 250 |
| G-06 | M1 (M2 models), M5 (backend) | 136 |
| G-07 | M1 | 132, 136 |
| G-08 | M2 | 246, 252 |
| G-09 | M1 (M2 API auth) | 136 |
| G-10 | M2 (M3 full metric list) | 247 |
| G-11 | M1 | 136 |
| NFR-LG01 | M1 | 106, 129 |
| NFR-LG02 | M1 | 106 |
| NFR-LG03 | M1 | 106, 126a |
| NFR-LG08 | M2 | 245 |
| NFR-LG09 | M2 | 245 |
| NFR-LG10 | M2, M3 | 245 |
| NFR-LG11 | M2 (match with metrics from M3) | 245 |
| NFR-LG12 | M2 | 245, 251 |
| NFR-LG14 | M2 | 245 |
| NFR-LG16 | M1 (HF token); M2 (API keys) | 131, 242 |
| NFR-LG17 | M1 (devices from M2) | 140, 203 |
| NFR-LG18 | M1 (memory split and fallback from M2) | 127, 205, 226 |
| NFR-LG20 | M1 | 126c |
| NFR-LG21 | M2 | 232 |
| NFR-LG23 | M2 | 245 |
| NFR-M01 | M2 | 247 |
| NFR-M02 | M1 | 107 |
| NFR-M03 | M2 (list grows at M3) | 247, 311c |
| NFR-M04 | M2 (unit), M3 (cross-check) | 247, 311c |
| NFR-M05 | M2 | 247 |
| NFR-M06 | M2 | 247 |
| NFR-M07 | M3 | 301, 310, 311c, 322a |
| NFR-M08 | M2 | 204, 247 |
| NFR-M09 | M2 (one-process), M5 (worker mode) | 232, 505a |
| NFR-M10 | M2 | 232 |
| NFR-M11 | M3 | 334, 334b |
| NFR-M12 | M3 | 330 |
| NFR-M13 | M2 | 248 |
| NFR-M14 | M1 | 104 |
| NFR-P01 | M1 | 134b, 508, 517, 519, 520, 521 |
| NFR-P02 | M1 | 133a, 134b |
| NFR-P03 | M1 | 132, 134a, 409, 435a, 435b |
| NFR-P04 | M1 (CPU), M2 (T4) | 133b, 222 |
| NFR-P05 | M2 | 254, 255, 256 |
| NFR-P06 | M2 | 253 |
| NFR-P07 | M2 (reported), M5 (target) | 256, 518, 519 |
| NFR-P08 | M3 | 316b, 319, 335b |
| NFR-P09 | M2 | 256 |
| NFR-P12 | M3 | 335, 335b |
| NFR-P14 | M3 (first run), M5 (published) | 336, 336b, 520, 521 |
| NFR-P15 | M2 (a), M3 (b) | 255, 256, 336, 336b, 424 |
| NFR-P17 | M3 | 335, 335b |
| NFR-P18 | M3 | 321b, 437c |
| NFR-P22 | M3 | 313 |
| NFR-P23 | M3 | 303, 313, 335b |
| NFR-P27 | M2 (binary), M3 (Docker) | 257, 331b |
| NFR-P29 | M2 | 257, 435a, 533b |
| NFR-R01 | M1 | 128 |
| NFR-R02 | M2 | 205, 249 |
| NFR-R03 | M3 | 308b |
| NFR-R04 | M2 | 206, 250 |
| NFR-R05 | M2 | 206 |
| NFR-R06 | M2 | 250 |
| NFR-R07 | M2 | 251 |
| NFR-R08 | M3 | 324 |
| NFR-R09 | M2 | 243, 309 |
| NFR-R10 | M3 | 323 |
| NFR-R11 | M3 | 323 |
| NFR-R13 | M2 | 203 |
| NFR-R14 | M2 | 225 |
| NFR-R15 | M2 | 226 |
| NFR-R16 | M2 | 220 |
| NFR-R18 | M2 | 229 |
| NFR-R19 | M2 | 250 |
| NFR-R20 | M2 | 246 |
| NFR-R22 | M3 | 324 |
| NFR-R23 | M2 | 231 |
| NFR-R24 | M3 | 331c, 333 |
| NFR-R30 | M3 | 325 |
| NFR-R33 | M3 | 326 |
| NFR-R34 | M3 | 326 |
| NFR-R35 | M1 | 104, 533a |
| NFR-R36 | M2 | 251, 533a |
| NFR-R37 | M3 | 333b, 533a |
| NFR-R38 | M2 (first flags), M3 (full set) | 249 |
| NFR-R39 | M3 | 327, 327b |
| NFR-R40 | M3 | 333 |
| NFR-S01 | M1 | 116a |
| NFR-S02 | M1 | 116a |
| NFR-S03 | M1 | 114b, 118b |
| NFR-S04 | M1, M2 | 116b, 244 |
| NFR-S07 | M2 | 236, 244 |
| NFR-S08 | M2 | 236 |
| NFR-S09 | M1 | 117 |
| NFR-S10 | M1 | 117 |
| NFR-S12 | M2 | 242 |
| NFR-S13 | M2 | 242, 247 |
| NFR-S14 | M2 (M3 at the latest) | 242 |
| NFR-S15 | M2 | 242 |
| NFR-S16 | M3 | 332c |
| NFR-S19 | M2 | 234, 322c, 406b, 407b, 438b |
| NFR-S20 | M2 | 243 |
| NFR-S21 | M2 | 233, 244 |
| NFR-S22 | M3 | 321b |
| NFR-S23 | M3 | 320, 437a |
| NFR-S24 | M1 (HF token); M2 (API keys) | 126c, 131, 242 |
| NFR-S25 | M1 | 101, 119a, 119b |
| NFR-S26 | M1 | 102 |
| NFR-S27 | M1 (source); M3 (images) | 103b, 332b, 533b |
| NFR-S28 | M1 (source); M3 (images) | 103a, 332b, 528 |
| NFR-S30 | M3 | 331, 331b |
| NFR-SC01 | M2 | 252 |
| NFR-SC03 | M3 | 328 |
| NFR-SC07 | M2 | 232 |
| NFR-SC08 | M3 | 303b, 310 |
| NFR-SC09 | M3 | 303 |
| NFR-SC10 | M3 | 303b |
| NFR-SC11 | M3 | 306, 307 |
| NFR-SC12 | M2 | 234 |
| NFR-SC13 | M3 | 312 |
| NFR-SC14 | M2 | 234 |
| NFR-SC16 | M2 | 229 |
| NFR-SC17 | M2 | 229 |
| NFR-SC18 | M3 | 334 |
| NFR-SC19 | M3 | 334 |
| NFR-SC20 | M3 | 334, 334b, 336d, 435a, 533b |
| NFR-SC26 | M1 | 102 |
| NFR-SC27 | M2 | 201, 258 |
| NFR-SC28 | M1 | 102 |
| NFR-SC30 | M2 (compile), M5 (run) | 202, 223, 258, 512, 513 |
| NFR-SC33 | M1 | 101, 130, 133a |
| NFR-SC34 | M2 | 201, 258 |
| TB-01 | M1 | 139 |
| TB-02 | M1 | 139 |
| TB-03 | M1 | 139 |
| TB-04 | M1 | 102 |
| TB-05 | M2 | 207 |
| TB-06 | M2 | 207, 254 |
| TB-07 | M1 | 139 |
| TB-08 | M2 | 208 |
| TB-09 | M1 | 108 |
| TB-10 | M1 | 121b |
| TB-11 | M2 | 220, 224 |
| TB-12 | M1 | 120 |
| TB-13 | M3 | 312, 318b, 321 |
| TB-14 | M1 | 124 |
| TB-15 | M2 | 238, 239 |
| TB-16 | M2 | 246 |
| TB-17 | M3 | 304, 310 |
| TB-18 | M4 | 409, 435a |
| TB-19 | M3 | 334, 334b |
| TB-20 | M3 (M5) | 332f, 532 |
| TB-21 | M2 | 254 |
| TB-22 | M2 | 254 |
| TB-23 | M1 | 134a |
| TB-24 | M1 (CPU), M2 (GPU) | 133b, 222 |
| TB-25 | M2 | 257 |
| TB-26 | M2 | 256 |
| TB-28 | M1 | 136 |
| TB-29 | M2 | 258 |
| TB-30 | M2 | 254 |
| UC-01 | M1 | 121b, 129, 132 |
| UC-02 | M2 | 239, 252 |
| UC-03 | M2 (generate-until), M4 (loglikelihood) | 241, 406b |
| UC-04 | M3 | 306, 334, 335b |
| UC-05 | M3 | 321, 321b |
| UC-06 | M2 (disconnect), M3 (deadlines) | 243 |
| UC-07 | M3 | 323 |
| UC-08 | M1 (model), M2 (device) | 118a, 203, 225 |
| UC-09 | M1 | 116a |
| UC-10 | M3 | 331, 331b |
| UC-11 | M3 | 332 |
| UC-12 | M1 | 126c |
| UC-13 | M2 (metrics, logs), M3 (dashboard) | 245, 247, 336c |
| UC-14 | M3 | 325 |
| UC-15 | M3 (outside restart), M5 (worker) | 331c, 333, 505b, 507 |
| UC-17 | M1 (CPU), M3 (GPU vs engines) | 134b |
| UC-18 | M2 (Nsight), M3 (`--trace-file`) | 248 |
| UC-19 | M1 (CPU), M3 (GPU row) | 137 |
| UC-20 | M2 (M4) | 224, 402a, 402b, 403 |
| UC-21 | M2 (HIP build), M5 (AMD run) | 223, 513, 514 |
| UC-23 | M2 | 240 |

**Should rows added on 2026-11-26** (listed here because they are the owner-approved additions):

| Requirement | First milestone | Tickets |
|---|---|---|
| FR-S20 | M4 | 438a, 438b |
| FR-S21 | M4 | 436a, 436b, 436c |
| FR-K20 | M4 | 437a, 437b, 437c |

**How to re-check:** ULIE-139 builds `tools/check_traceability.py`; from M1 on it compares this
table with the tests that carry `REQ:` tags. A new Must row with no ticket is a gap to fix in this
file before the milestone closes.
