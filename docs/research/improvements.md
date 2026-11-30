# ULIE: what to improve before and during the build

## 1. In one paragraph

ULIE's design is sound and mostly matches 2026 production practice. That includes a vLLM V1-style token-budget scheduler, paged KV with a hash-chain prefix cache, a single engine thread, vendor GEMM, own memory-bound kernels and HIP compiled from one CUDA source. Three things need to change. First, **the world moved**. mudler/vllm.cpp, now at localai-org/vllm.cpp, is already "a C++ vLLM, one binary, no Python". It is Apache-2.0, has about 498 stars and about 6,836 commits since July 2026, and is mostly agent-written. ULIE cannot win on breadth. It can win on readability, on running on T4/Turing, on native Windows, on one CUDA/HIP source that covers AMD Instinct and Radeon, and on honest benchmarks ([vllm.cpp](https://github.com/localai-org/vllm.cpp)). Second, **a few design decisions are cheap now and very expensive later**. These are an async-shaped engine loop, graph-safe buffers, a backend-owned KV layout, a compile-time warp size, a deterministic block hash and a multi-device process model. vLLM rewrote its runner twice over exactly these points ([MRV2](https://vllm.ai/blog/2026-03-24-mrv2)). Third, **the plan has the wrong shape**. Phase 0 produced 34,582 lines of docs (the doc-size cap is already about 17% over) and 673 requirement IDs. On the current ticket order the first CPU token comes at about day 32, the first GPU token at about day 73 and the MVP at about day 181. Peers that shipped went the other way: a small correct runner first, then public, then measured commits. The core recommendation is to keep the production bar but reorder the work. Make the few P0 design decisions, ship a first token in about 2 weeks, make the repo public, and tag a credible v0.1 in about 10-14 focused weeks. Move hardening behind that release.

## 2. Where ULIE stands vs the world

### Peer and production engines

| Project | Language / size | No Python at run time | T4 (sm75) | Windows | AMD | Paged KV + CB | OpenAI server | Adoption signal |
|---|---|---|---|---|---|---|---|---|
| **ULIE (plan)** | C++20, no code yet | Yes | Yes (reference GPU) | Tier plan (ADR-0008) | One CUDA source via HIP; MI300X at M5 | Planned (S3 Python spike passed, 4.52x) | Planned | Private repo |
| vllm.cpp | C++20, very large, agent-written | Yes (66 MiB binary) | **No** (sm_80+ only) | **No** archives | ROCm proven only on gfx1151; discrete AMD unverified | Yes, plus radix, FP8 KV, spec decode | Yes, plus 38 tool parsers | ~498 stars |
| nano-vllm | Python, ~1,200 lines | No | Unverified (needs flash-attn) | No | No | Yes | No (offline only) | 16.6k stars; no commits since Apr 2026 |
| mini-sglang | Python, ~5k lines | No | Unverified | No (Linux, JIT kernels) | No | Yes, plus radix and overlap | Yes | 5.7k stars |
| llama.cpp | C/C++, large | Yes | Yes | Yes | HIP (built upstream) | Not vLLM-style | Yes, plus /v1/messages | Very large |
| vLLM / SGLang | Python + kernels | No | Partly (Marlin now sm75) | No | Yes (AITER) | Yes | Yes | Very large |
| tiny-vllm | C++/CUDA course | Yes | Unstated | Unstated | No | Yes | Unstated | 1.2k stars |
| RyanXiaoo/infer, AarnavNoble/llm-engine, JayeshNikam36/cuda-llm-engine | C++/CUDA, solo | Yes | Varies | Unstated | No | Yes | Some | 0-5 stars |
| MarcVivas/llm-inference | C++23/HIP | Yes | No | Unstated | RDNA2, beats llama.cpp decode (70.1 vs 64.6 tok/s) | Single model | No | Low |
| microLLM-rocm | C++/ROCm | Yes | No | Unstated | MI300X; Radeon is an open gap | Unstated | Unstated | Low |

Sources: [vllm.cpp](https://github.com/localai-org/vllm.cpp), [BUILD.md](https://raw.githubusercontent.com/localai-org/vllm.cpp/HEAD/docs/BUILD.md), [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm), [mini-sglang](https://github.com/sgl-project/mini-sglang), [tiny-vllm](https://github.com/jmaczan/tiny-vllm), [infer](https://github.com/RyanXiaoo/infer), [llm-engine](https://github.com/AarnavNoble/llm-engine), [cuda-llm-engine](https://github.com/JayeshNikam36/cuda-llm-engine), [llm-inference](https://github.com/MarcVivas/llm-inference), [microLLM-rocm](https://github.com/walkinglabs/microLLM-rocm).

### True differentiators (supported by the evidence)

1. **Readable but production-hardened C++.** Readable engines win adoption: nano-vllm has 16.6k stars and tiny-vllm 1.2k. Plain C++ engines with no learning layer sit at 0-5 stars. vllm.cpp is too large to read.
2. **Runs on the GPUs people have.** T4/Turing, which vllm.cpp lacks. Native Windows and macOS CPU, which vllm.cpp also lacks.
3. **One CUDA source for both AMD families.** Instinct and Radeon. Nobody covers discrete AMD well in a C++ server.
4. **A documented decision trail and strict benchmark honesty.** 22 ADRs, misses published.
5. **Hybrid CPU/GPU placement on top of a real CPU path.** This would be MoE experts on CPU. It is open ground for a portable engine.

### Real gaps

- Nothing exists yet: no src/, no public repo, no download.
- The "Universal" pitch is the same as vllm.cpp's and is not credible at v1. G-01 validates only CPU and NVIDIA.
- Tested sizes stop at 7B (G-02). INT4 and MoE are only "Should".
- Not routable by Kubernetes inference gateways: `ulie_` metric names, and DP-44 is "Won't".
- No tool calling or structured output in v1 (NG-15).
- No open-source project layer: no CONTRIBUTING, AI policy, issue templates or docs site. SECURITY.md is only a Should at M3.
- The "tinyserve" name collides with the TinyServe ICML 2025 paper ([arXiv](https://arxiv.org/pdf/2509.12211)).

## 3. Top 15 improvements

Ranked by value divided by effort. S/M/L = small/medium/large.

| # | Improvement | Why | ULIE today | Change | Priority | Effort | Confidence |
|---|---|---|---|---|---|---|---|
| 1 | **Reposition, rename, go public at first token** | Without a niche, ULIE loses a breadth contest with vllm.cpp. Public repos unlock free CI, attestations and contributors. | README "Universal" (D8, ADR-0002); private (D5); RK-28; name "tinyserve" | New tagline around readable + T4 + Windows + one CUDA/HIP source. "How ULIE differs" table. Rename to `ulie`. Public at the first token. | P0 | S | High |
| 2 | **Re-sequence: first token in ~2 weeks, v0.1 in ~10-14 weeks** | Owner pace and motivation are the top risks (RK-02, RK-06, RK-11, all scored 20) | First CPU token ~day 32.5 (ULIE-121a), GPU ~day 73, MVP ~day 181 | Checkpoints CP0-CP5 (Section 6). Move SBOM, repro builds, YAML, Tier 2 CI and worker mode after v0.1. | P0 | S | High |
| 3 | **Enforce the doc freeze; agent rules as hooks, not prose** | 673 IDs are 673 sync obligations once code exists | 34,582 doc lines vs a 29,476 cap (DF/RK-06); CLAUDE.md still says "research phase" | Close phase 0. ~40-line CLAUDE.md. AGENTS.md. Archive PRD/NFR as design history. Backlog becomes GitHub issues. CI check on doc-only growth. | P0 | S | High |
| 4 | **Executable, protected oracles** | Agents write the code (RK-31). Editable tests turn speed into silent wrong output (RK-01). | ADR-0021, NFR-P03 ≥99% greedy at batch 1; goldens are not protected | Protected tests/golden via hook + CODEOWNERS. Exact match except at recorded near-ties. Batch, order, chunking and cache invariance tests. vLLM as second oracle. NaN poison, canaries, shuffled pages, `selftest --mutants`. | P0 | M | High |
| 5 | **Async-shaped engine loop** | Every major engine ships overlap on by default. Retrofitting is what forced vLLM's MRV2 rewrite. | FR-S21 Should at M4 using a SGLang FutureMap; FR-E02 rows | Loop with a depth knob (1 now, 2 later). vLLM-style output placeholders. Sampler writes into the request's state row. Row index ≠ batch slot (idx_mapping). Preemption = finish + re-add. | P0 | M | High |
| 6 | **Graph-safe forward, pinned staging ring, counter-based RNG** | Retrofitting graph safety changes every kernel contract. Pinned-buffer races give wrong tokens only under load. | FR-E06 graphs M4; FR-E03 one sync; FR-D04 RNG unspecified | Fixed-address device inputs. Sizes read from device memory. One `forward(StepInputs&)` for warm-up, capture and run. K≥2 pinned ring gated by events. Philox(seed⊕seq, position). | P0 | M | High |
| 7 | **KV layout and block-hash decisions** | Changing either after kernels or external indexes exist is a rewrite | ADR-0016 fixes NHD per layer; hash seed and field order unpinned | Page table stays engine-wide. Bytes inside a block come from `AttentionBackend::kv_layout()`. All-layer contiguous block where the backend allows. Versioned deterministic hash (tenant, adapter, mm order). Reserve a `State` layer kind. | P0 | S | Medium-High |
| 8 | **Compile-time warp size, 64-bit lane masks, GPU-less HIP CI** | ROCm 7 made `warpSize` non-constexpr. 32-bit ballots drop lanes 32-63 on MI300X. | ADR-0007 / S2 pick W at run time; S2 P3/P4 never ran | `ULIE_WARP` from `__GFX9__`. `lane_mask_t`. Copy llama.cpp's hip-quality-check (gfx942/90a/1100, -Werror, VGPR/spill/occupancy gates). | P0 | S | High |
| 9 | **Benchmark honesty machinery** | Peers saw 2x swings on identical rented GPUs | NFR-P01/P02: median of 3 + environment.json | Interleaved A/B in one session. Record clocks, temperature and throttle reasons. Noise band. Ratios as headlines. CI ties doc numbers to results JSON. progression.csv. Optimisation log including failures. Goodput at stated SLOs. | P1 | S | High |
| 10 | **Plan for host overhead on small models** | Every small-engine peer lost to vLLM mainly on host overhead, not kernel speed | NFR-P07 70%; NFR-P28; graphs and overlap in M4 | Step-timeline benchmark in M3. Decode graphs first in M4 and protected from slipping. GPU-side input prep. Fuse `qknorm_rope_kvwrite` and `add_rmsnorm` in M2-M3. Split-KV decode from day one. NFR-P07 stretch target 85%. | P1 | M | High |
| 11 | **INT4 on the free T4, then 30B-70B without TP** | INT4 is the only route to 30B+ on the budget. Marlin now supports sm75. | FR-M73/FR-G18 Should M4; G-02 0.1B-7B | Vendor vLLM gptq_marlin for sm75-89. GPTQ, AWQ and compressed-tensors layouts. Must for v1.0. Prove 32B on 2xT4 and 70B INT4 on one rented 48 GB GPU. Fused, capturable INT4 MoE op. | P1 | L | High |
| 12 | **Security intake and 2026 CVE classes** | Hostile model files and side endpoints are where 2026 CVEs landed | NFR-S31 SECURITY.md Should M3; fuzz list in ADR-0020 | SECURITY.md at CP1 with scope, PoC rule and private reporting. Fuzz the reasoning and tool parsers and the SSE writer. Objects used off the engine thread are immutable. Metric labels from a closed enum. TSan on the full server suite. | P0 | S-M | High |
| 13 | **Gateway and proxy readiness** | 2026 Kubernetes inference routes and scales on vLLM metric names. 60 s proxies kill silent streams. | ADR-0019 `ulie_` names; DP-44 Won't; NFR-R30 25 s drain; no SSE keep-alive; cpp-httplib thread per stream | vLLM-name metric alias set + `cache_config_info`. SSE `: keep-alive` and `X-Accel-Buffering: no`. 120 s drain + preStop. Connection ceiling ≥ max_num_seqs + queue + 4 reserved threads. | P1 | S-M | High |
| 14 | **Open-source project layer** | Contributors need a way in. AI-built code must be disclosed under 2026 norms. | No CONTRIBUTING, CoC, templates, docs site or AI policy; CLAUDE.md forbids AI attribution | CONTRIBUTING, CoC, GOVERNANCE, DCO, issue forms, labels, AI-assistance policy (Assisted-by trailer or a stated policy). Scorecard action. Best Practices badge. MkDocs site. CPU pre-releases from CP1. Generated support matrix. | P1 | M | High |
| 15 | **Agent-era API surface after v0.1** | Agent clients need tools, JSON schema and Responses/Messages | FR-A27/A28 Later; FR-A13 Later; FR-A14 Anthropic Won't; FR-D16 spec decode Later | JSON schema (XGrammar) and one tool family at M4. Anthropic `/v1/messages` and a stateless Responses subset in v1.x. N-gram speculation as the first v1.x item, with the seam reserved now. | P2 | L | Medium |

Sources for the table are in the area sections below.

## 4. Change before writing any code (P0)

These should go in as short decision entries and ADR amendments. Do not expand the PRD.

- [ ] **D23 Positioning and name.** Retire "tinyserve". Drop "Universal" as the lead claim. New README tagline plus a "How ULIE differs" table (vllm.cpp, nano-vllm, mini-sglang, llama.cpp, tiny-vllm). Add vllm.cpp to the landscape notes, and promote it in D20 from Could to Should as the CPU baseline.
- [ ] **D24 Phase 0 closed.** Doc freeze enforced. CLAUDE.md rewritten for the build phase. AGENTS.md added. PRD, NFR and research archived under `docs/design-history/`. Backlog moved to GitHub issues for the next checkpoint only.
- [ ] **D25 Working plan = checkpoints CP0-CP5** (Section 6), replacing M1-M5 ordering. Define v0.1. Spikes S1/S2 no longer gate M1. Run one scripted Kaggle day (S0, S1, S2, K2) and record the result, whatever it is.
- [ ] **D26 Oracle rules.** Goldens and tolerance tables are protected (hook + CODEOWNERS). Tests land in a separate commit before the code. CPU FP32 gate is exact greedy plus per-layer activation diffs. GPU gate is 100% at non-near-tie steps. Invariance suite. vLLM as second oracle. Kernel poison, canary and mutant rules added to ADR-0021.
- [ ] **D27 Engine loop shape (amends ADR-0017 / FR-S21 / FR-E02).** Depth parameter. Output placeholders instead of FutureMap. Sampler writes into the request's state row. Row ≠ batch slot via idx_mapping. Staged-diff block-table updates. Preemption = finish + re-add. One compute stream per step. The engine never calls device synchronize. Requests that need host state (grammar mask, host-side stop strings) run at depth 1.
- [ ] **D28 Graph-ready forward + pinned ring + Philox RNG (amends architecture §4.3/§4.7, FR-D04/FR-G06).**
- [ ] **D29 KV decisions (amends ADR-0016).** Backend-owned intra-block layout. All-layer contiguous physical block, with the FlashInfer stride trade-off recorded. Per-backend preferred block size. Versioned deterministic hash with fixed field order and an `adapter_id` slot. Reserved `State` layer kind with a design test at M3.
- [ ] **D30 Warp and lane-mask rules (amends ADR-0007 and S2 vendor.h).** HIP compile CI from llama.cpp's template, with gfx942, gfx90a and gfx1100 as targets.
- [ ] **ADR-0023 Multi-device execution model.** One process per GPU rank, with rank 0 scheduling and broadcasting the StepPlan. host_comm / device_comm split. NCCL graph-capture rules. Weight placement as a tensor→device map from the first loader. `WeightSource` reads byte ranges.
- [ ] **D31 AI-assistance policy.** Choose between an `Assisted-by:` trailer and a stated policy without trailers. This resolves the "no AI attribution" rule before the repo goes public.
- [ ] **D32 Security at CP1.** SECURITY.md and private vulnerability reporting. Side-endpoint lifetime rule (immutable shared objects, no sleep/reload in v1). Metric labels from a closed enum.
- [ ] **D33 Readability budget.** Core engine (scheduler, block pool, prefix index, loop, runner; no kernels or tests) stays at or under about 12-15k lines at v1.0, tracked with `scc` in CI. Source files flagged above ~1,000 lines. `docs/READING.md` path.

## 5. Recommendations by area

### 5.1 Architecture and engine core

- **Keep the single-process engine thread (D17).** mistral.rs uses the same shape. Python engines use processes mainly to escape the GIL ([mistral.rs](https://ericlbuehler.github.io/mistral.rs/developer/architecture/)).
- **Copy vLLM's placeholder model, not SGLang's FutureMap.** vLLM's async scheduler is a 62-line subclass ([source](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/core/sched/async_scheduler.py)). SGLang force-disables overlap for mixed chunked prefill, and ULIE's unified step is always mixed ([walkthrough](https://leeon-k.github.io/assets/blog/2026-04-14_scheduler-overlap/)). The MRV2 move of input prep to the GPU gave +56% on Qwen3-0.6B ([MRV2 blog](https://vllm.ai/blog/2026-03-24-mrv2)).
- **Decouple state rows from batch order, and stage block-table diffs** ([MRV2 design](https://docs.vllm.ai/en/latest/design/model_runner_v2/)).
- **One step-output message per step,** fanned out by a dispatcher. Use HF `DecodeStream` through the Rust shim instead of a hand-written UTF-8 hold-back ([tokenizers](https://huggingface.co/docs/tokenizers/v0.23.2/api/decoders)). Add a `stream_interval` setting.
- **Structured output under overlap:** write the depth-1 rule now. vLLM needed several fix PRs after async went on by default ([#27679](https://github.com/vllm-project/vllm/issues/27679)).
- **C ABI (ADR in M2):** `include/ulie.h` with `ULIE_ABI_VERSION`, append-only params structs with `*_params_default()`, `ulie_last_error()`, and no exceptions across the boundary. Add a CMake Config package. This is how vllm.cpp reaches LocalAI users ([LocalAI blog](https://localai.io/blog/why-we-write-our-own-engines/)).
- **Code-size rules:** split the runner by concern and put per-architecture logic behind one ModelState-like seam. vLLM's V1 runner grew past 6,700 lines. TensorRT-LLM dropped its engine-build step ([TRT-LLM](https://nvidia.github.io/TensorRT-LLM/latest/legacy/tensorrt-backend-removal.html)). ULIE should never add one.
- **M5 worker mode:** detect a dead worker through the OS (pidfd/waitpid, a process handle, channel EOF), never through a health RPC ([vLLM dead child](https://discuss.vllm.ai/t/v1-engine-child-process-dies-unnoticed-check-health-is-a-no-op/856)).

### 5.2 Kernels and portability

- **Warp size and masks:** compile-time constant and 64-bit masks on HIP ([HIP 7 changes](https://rocm.docs.amd.com/projects/HIP/en/latest/hip-7-changes.html), [llama.cpp common.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/common.cuh), [vLLM #20330](https://github.com/vllm-project/vllm/pull/20330)).
- **GPU-less ROCm CI with register and spill gates:** copy [hip-quality-check.yml](https://github.com/ggml-org/llama.cpp/blob/master/.github/workflows/hip-quality-check.yml). Do the same for CUDA with `-Xptxas -v`. Track binary size and build time per arch, and generate instance files from one list.
- **Build order:**
  - M2: vendor.h + CI, `add_rmsnorm`, `qknorm_rope_kvwrite`, SiLU-mul, sampler, split-KV paged decode.
  - M3: FlashInfer behind the registry if S1 passes, sort-free top-k/top-p, int8 KV with accuracy gates, Marlin INT4.
  - M4: own Turing-MMA prefill, sliding window, GGUF.
  - M5: MI300X correctness plus AMD fast-path evaluation.

  Sources: [FlashInfer intro](https://flashinfer.ai/2024/02/02/introduce-flashinfer.html), [vLLM fusion pass](https://docs.vllm.ai/en/latest/api/vllm/compilation/passes/fusion/qk_norm_rope_kvcache_fusion/).
- **T4 constraints block for own prefill:** FP16 only, mma m16n8k8, ≤64 KB shared memory per block, no cp.async (unverified for sm75 specifically). Use llama.cpp's Turing MMA flash-attention as the reference ([fattn-mma-f16](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn-mma-f16.cuh)).
- **Tolerances:** NMSE per op plus a NaN/inf guard. Generate an op-support CSV and keep docs/ops.md in sync through CI ([test-backend-ops](https://github.com/ggml-org/llama.cpp/blob/master/tests/test-backend-ops.cpp)). Add replayable shape traces ([FlashInfer-Bench](https://arxiv.org/abs/2601.00227)).
- **AMD fast path order:** FlashInfer ROCm port first, since it shares the plan/run API and CSR page table ([repo](https://github.com/AMD-Ecosystem/flashinfer)). Then HipKittens, which is C++ headers ([paper](https://arxiv.org/abs/2511.08083)). Then aiter/CK. Ported decode trails AITER by 2.65-4.4x ([vLLM ROCm](https://vllm.ai/blog/2026-02-27-rocm-attention-backend)), so publish MI300X results as correctness results.
- **Validate RDNA:** NFR-SC32 assumes RDNA cards are not rentable, and that is wrong. Vast.ai lists the RX 7900 XTX and RX 6800 XT ([Vast](https://vast.ai/pricing/gpu/RX-7900-XTX)). Add gfx1100 and gfx1030 compile targets now and one ~$1-3 run at M5.
- **Tile DSLs:** record in ADR-0004 why CuTe DSL, ThunderKittens, TileLang and Triton are rejected for the core (Python/JIT or sm80+). They are allowed only as offline generators with provenance.
- **Sanitizers and profiling:** memcheck, racecheck and synccheck per kernel PR; initcheck nightly. Do not count on ncu on Kaggle (inference, unverified). Use own byte counts for roofline %. Add `kernels/PROVENANCE.md` listing what was ported from where.

### 5.3 Memory and scheduling

- **All-layer contiguous KV block:** vLLM 0.12 got about 10x faster offload this way ([KV offload blog](https://vllm.ai/blog/2026-01-08-kv-offloading-connector)). Ship FR-K14 as a real two-call interface with a no-op implementation.
- **Fake-runner invariant tests from vLLM's 2026 bug list:** progress/livelock, no immediate re-preemption, atomic n>1 admission, deferred free safety, property fuzzing with tiny pools ([v0.31](https://github.com/vllm-project/vllm/releases/tag/v0.31.0), [v0.30](https://github.com/vllm-project/vllm/releases/tag/v0.30.0), [v0.34](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)).
- **Block size per backend:** vLLM defaults to 64, but ROCm stays at 16. Add partial-block reuse via CoW and leaf-first eviction in the radix index ([TRT-LLM KV](https://nvidia.github.io/TensorRT-LLM/1.2.0/features/kvcache.html)).
- **Cache-aware admission** within a bounded window, with an age cap (Should M4). **Retention priority** to pin system prompts (Could). Measure both before committing to radix.
- **Sort-free sampling:** Qrita-style pivot selection or FlashInfer rejection sampling, keeping the chi-square gate ([Qrita](https://arxiv.org/pdf/2602.01518)).
- **Graphs:** full graphs only for pure-decode steps; mixed steps run eager. Size the KV pool after capture. vLLM reports 1.2x-2.6x from graphs (the 2.6x is a vendor claim and unverified), so replace NFR-P19's fixed expectation with "measure".
- **Quantized KV:** FP32 accumulation, a ≥32k-key reduction test, and a needle/RULER-lite check at 4k-16k. vLLM saw needle accuracy drop from 91% to 13% before an accumulation fix ([FP8 KV](https://vllm.ai/blog/2026-04-22-fp8-kvcache)). Test per-channel key scales (KIVI). Report the break-even context, which vLLM measured at about 7k on H100.
- **Calibrate the token budget per device** at warm-up: the smallest count within ~10% of peak ([Sarathi-Serve](https://arxiv.org/html/2403.02310v3)).
- **Optional `--batch-invariant` mode** (Could M4) to make GPU A/B tests exact ([Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), [vLLM docs](https://docs.vllm.ai/en/latest/features/batch_invariance/)).
- **Minimal priority field** (Could M4). Verify vLLM's sign convention first.
- **CPU KV offload** stays post-v1 and becomes the first v1.x memory item.

### 5.4 Big models and multi-GPU

- **INT4 as Must for v1.0:** Marlin sm75 was merged in Dec 2025 ([PR #29901](https://github.com/vllm-project/vllm/pull/29901)). Turing uses an FP16 accumulator, so report T4 KL separately. Accept GPTQ, AWQ and compressed-tensors layouts.
- **70B on one 48 GB GPU:** RTX A6000 at about $0.33-0.49/h ([RunPod](https://www.runpod.io/pricing)). Rebase G-02 to "32B on 2xT4 / 24 GB, 70B INT4 on one 48 GB GPU".
- **MoE:** device-side router plus sort/align plus one padded grouped GEMM, so the step stays graph-capturable. cuBLAS grouped GEMM needs host sizes, so use it only as an eager baseline ([cuBLAS](https://developer.nvidia.com/blog/introducing-grouped-gemm-apis-in-cublas-and-more-performance-updates)). Real-weight target: Qwen3-30B-A3B INT4.
- **Hybrid placement (Should M5):** `--gpu-layers`, `--cpu-experts` and auto-fit. Community reports show llama.cpp `--n-cpu-moe` doubling decode on 12 GB cards ([guide](https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide)).
- **Layer split** as the first multi-GPU mode (Should M5). It is llama.cpp's default and tolerates PCIe ([multi-gpu.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/multi-gpu.md)). Rephrase NG-02 to exclude only micro-batched PP.
- **TP after v1:** NCCL first, a real P2P probe, then one-shot custom all-reduce for TP=2, then a fused all-reduce + RMSNorm ([vLLM AR](https://docs.vllm.ai/en/v0.17.0/api/vllm/distributed/device_communicators/all_reduce_utils/), [TokenWeave](https://arxiv.org/pdf/2505.11329), [NCCL + graphs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html)).
- **Loader:** byte-range `WeightSource`, a threaded pread/O_DIRECT reader, and slicing and repacking on the GPU. The default safetensors-style path tops out around 5 GB/s; fastsafetensors reached 26 GB/s ([fastsafetensors](https://arxiv.org/html/2505.23072v1)).
- **AMD INT4:** Marlin does not port. Plan own dequant + hipBLASLt for prefill and a HIP INT4 GEMV for decode. GGUF Q4_K is the portable 4-bit format on AMD ([vLLM quant table](https://raw.githubusercontent.com/vllm-project/vllm/main/docs/features/quantization/README.md)).
- **Weight-only reads of FP8 block-128 and MXFP4 checkpoints** on GPUs without FP8/FP4 math (Should M4/M5) ([vLLM gpt-oss](https://vllm.ai/blog/gpt-oss)).
- **Memory planner** that proposes concrete fixes when a model does not fit, tested on CPU CI with fake budgets.
- **Cheap proof plan:** Kaggle 2xT4 baselines (vLLM TP=2, llama.cpp layer/tensor), one T4 with CPU experts, about 10 hours on an A6000. Total under about $30.

### 5.5 Production operations

- **Gateway API Inference Extension protocol:** vLLM-name metric alias set plus `cache_config_info`. Change DP-44 to a tested kind InferencePool example at M5 ([protocol](https://raw.githubusercontent.com/kubernetes-sigs/gateway-api-inference-extension/main/docs/proposals/003-model-server-protocol/README.md)).
- **Drain:** default 120 s, `preStop.sleep` 10 s, grace period about 150 s, final SSE error `server_shutting_down`. Dynamo defaults to 900 s ([Dynamo](https://docs.nvidia.com/dynamo/latest/user-guides/fault-tolerance/graceful-shutdown)).
- **SSE keep-alive** every 15 s after admission, plus `X-Accel-Buffering: no`.
- **HTTP ceiling invariant** and a reserved ops path. 256 streams is the M3 gate. Pre-decide the async server fallback (Asio/Beast or uWebSockets).
- **CVE classes** from llama.cpp and vLLM in 2026: side endpoints bypassing the queue, sleep-transition races, a parser double free, label cardinality ([CVE-2026-43632](https://access.redhat.com/security/cve/cve-2026-43632), [CVE-2026-43631](https://access.redhat.com/security/cve/CVE-2026-43631), [CVE-2026-107183](https://access.redhat.com/security/cve/CVE-2026-107183), [CVE-2026-105759](https://access.redhat.com/security/cve/CVE-2026-105759)).
- **KV events:** vLLM-compatible wire format behind an optional flag at M5 ([Dynamo KV events](https://docs.nvidia.com/dynamo/v1.3.0/integrations/kv-cache-integrations/kv-events-for-custom-engines.md)). The deterministic hash is decided now (D29).
- **Time-to-ready NFR** with per-phase gauges. vllm.cpp reports 53 s vs vLLM's 780 s, which it notes is not like-for-like.
- **Smaller items:**
  - Pass `traceparent` through to logs now; OTLP export later ([OTel GenAI](https://raw.githubusercontent.com/open-telemetry/semantic-conventions-genai/main/docs/gen-ai/gen-ai-metrics.md)).
  - Alert rules checked by promtool, plus a runbook.
  - Exit code 6 for sticky device errors, logged with the GPU UUID.
  - Quotas belong at the gateway ([Envoy AI Gateway](https://aigateway.envoyproxy.io/docs/capabilities/traffic/usage-based-ratelimiting)), with an option to force stream usage chunks.
  - LoRA hooks reserved now; LoRA itself after v1.

### 5.6 Open-source project setup

- **Community files:** CONTRIBUTING (bug fix needs a failing test), Contributor Covenant, GOVERNANCE (BDFL, 7-day triage), DCO (no CLA), issue forms (wrong output vs HF, perf, model request, RFC), PR template with AI disclosure, CODEOWNERS, labels, NOTICE, REUSE.toml, CITATION.cff ([vLLM templates](https://github.com/vllm-project/vllm/tree/main/.github/ISSUE_TEMPLATE), [llama.cpp CONTRIBUTING](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/CONTRIBUTING.md)).
- **AI policy:** human accountability, no batch or agent-only PRs ([llama.cpp AGENTS.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/AGENTS.md), [LLVM](https://llvm.org/docs/AIToolPolicy.html), [kernel](https://docs.kernel.org/next/process/coding-assistants.html)). Hidden AI authorship in a public repo will be noticed.
- **SECURITY.md** modelled on vLLM's severity tiers plus llama.cpp's scope and PoC rules ([vLLM](https://raw.githubusercontent.com/vllm-project/vllm/HEAD/SECURITY.md), [llama.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/SECURITY.md)). Add the GGUF CVE PoCs to the fuzz corpus ([CVE-2026-27940](https://nvd.nist.gov/vuln/detail/CVE-2026-27940), [CVE-2026-33298](https://nvd.nist.gov/vuln/detail/CVE-2026-33298)).
- **GPU CI lanes:**
  - Every PR: CPU suites plus HIP/CUDA compile-only.
  - Nightly or on `/gpu-ci`: HF Jobs T4 or Modal ($30/month credit) ([HF Jobs](https://huggingface.co/blog/github-ci-hf-jobs), [Modal](https://modal.com/pricing)), with Kaggle `kernels push` as a free fallback.
  - Per release: rentals plus AMD Developer Program credits ([AMD](https://www.amd.com/en/developer/resources/technical-articles/2026/how-to-claim-amd-cloud-credits.html); the credit amount is unclear).
  - GPU jobs never run on fork PRs without maintainer approval of that exact commit ([SGLang](https://raw.githubusercontent.com/sgl-project/sglang/HEAD/.github/MAINTAINER.md)).
- **Releases:** CPU pre-releases from CP1, a nightly edge build, and later a release train with three gates (CI, perf, accuracy) where releases slip rather than lower the bar ([vLLM quality](https://vllm.ai/blog/2026-07-16-keeping-vllm-production-quality)). Immutable releases, attestations, per-archive `.sha256` and a `release-index.json` ([GitHub](https://github.blog/changelog/2025-10-28-immutable-releases-are-now-generally-available/)).
- **Supply-chain signals:** Scorecard action, Best Practices "passing" by CP1-CP2 ([criteria](https://www.bestpractices.dev/en/criteria/0)), Dependabot for action SHAs.
- **Generated artefacts:** compatibility matrix with per-feature status labels (correct / fast with ratio / build-only / untested). A MkDocs user site separate from the design docs. A benchmark dashboard rendered from results JSON with Pareto views ([InferenceX](https://github.com/SemiAnalysisAI/InferenceX)).
- **Distribution ladder:** archives + install script, then GHCR + own Homebrew tap, then core repos after real use ([Homebrew policy](https://docs.brew.sh/Acceptable-Formulae)).
- **Launch:** Show HN and r/LocalLLaMA at the first GPU result, 10-15 good-first-issues, GitHub Discussions instead of Discord, and a "not affiliated" trademark note.

### 5.7 Plan and execution

- **Two review lanes.** Core code (block pool, scheduler, kernels, sampler, loop) gets the quiz, a line-by-line review and a written "why". Plumbing is agent-written against oracles and merged on green CI plus a skim. Cap PRs at about 400 lines excluding tests and goldens.
- **Port the S3 scheduler right after the first CPU token.** Run it under ASan on CPU before any GPU work.
- **Move n>1 CoW sequence groups to the prefix-cache checkpoint,** but keep ref counts in the pool from day one. Radix, overlap and beam search stay one-line issues until a profile justifies them.
- **Learning in public:** milestone write-ups as one series, the progression table, and the optimisation log including failures. Peers' write-ups brought 250-1,200 stars ([yalm](https://andrewkchan.dev/posts/yalm.html)).

## 6. Revised roadmap proposal

Week counts are estimates and unverified. Rule: if a checkpoint takes more than 1.5x its estimate, cut breadth from the next one. Never cut oracle tests.

| Checkpoint | What ships | Done-checks |
|---|---|---|
| **CP0 Close phase 0** (≤1 week, by 2026-12-09) | D23-D33 recorded. CLAUDE.md and AGENTS.md rewritten. Golden-protection hook. HF activation-dump tool. One Kaggle day for S0/S1/S2/K2. First `src/` commit. | Doc line count frozen. Spike results logged. Hook blocks edits to goldens. |
| **CP1 First token** (~2-3 weeks) | CPU FP32 Qwen3-0.6B. `ulie generate`. Linux CI with ASan/UBSan. Bounded safetensors reader. Pinned FetchContent. Repo public as `ulie`. SECURITY.md, CONTRIBUTING, CoC, templates, Scorecard. Tag v0.0.1 as a CPU pre-release. | Exact greedy match with HF on the fixed corpus. Per-layer diffs within tolerance. progression.csv started. |
| **CP2 Serving core on CPU** (~2 weeks) | C++ block pool (with ref counts), block tables and token-budget scheduler ported from S3. Loop with depth=1 and placeholders. Continuous batching. Minimal `/v1/chat/completions` with SSE and keep-alive. | Trace replay identical to the S3 oracle step by step. Batched = unbatched exactly on CPU. Invariant fuzz (progress, atomic n>1, frees). |
| **CP3 First GPU release, v0.1** (~4-5 weeks) | CUDA on T4: cuBLAS, fused `add_rmsnorm` and `qknorm_rope_kvwrite`, split-KV paged decode, simple prefill, greedy and temperature sampler. Graph-ready buffers. HIP compile CI with resource gates (gfx942/90a/1100). Linux CPU and CUDA tarballs. | GPU greedy 100% at non-near-tie steps vs HF and vLLM. Kernel grid with poison, canaries, shuffled pages and mutants. Sanitizers clean. One interleaved-run table vs vLLM, llama.cpp and nano-vllm at 1/8/32 users, with a "misses and not done" list. Step-timeline report. Public post. |
| **CP4 MVP parity, v0.5** (~6-8 weeks) | Hash-chain prefix cache with deterministic hash. n>1 CoW. Chunked prefill. Preemption. Sort-free GPU sampler with Philox. Penalties and logprobs. vLLM-alias metrics. Admission/503. 120 s drain. Docker CPU/CUDA. Fuzzers including parsers. Tier 2 CI weekly. Decode CUDA graphs. Marlin INT4 on T4. int8 KV with needle gate. C ABI v1. Docs site. Generated compatibility matrix. | Equals today's MVP done-checks. 256-stream gate. 1-hour soak. Qwen3-32B INT4 on 2xT4 or one 24 GB GPU. Goodput at stated SLOs. |
| **CP5 v1.0 hardening and breadth** (driven by issues) | Overlap at depth 2 if the A/B wins. JSON schema + one tool family. Fused INT4 MoE. Layer split. CPU expert offload. 70B INT4 on one 48 GB GPU. MI300X and RDNA3 correctness runs. SBOM, reproducible builds, attestations, worker mode, kind InferencePool example, alert rules. | Release train with three gates. Scorecard ≥7. Best Practices passing. Every README number generated from results JSON. |

**v1.x first items:** n-gram/suffix speculation (the k-token seam already exists), CPU KV offload tier, `/v1/messages`, a Responses subset, KV-event publisher, TP=2, Qwen3.5 Gated DeltaNet path, LoRA.

## 7. What to learn from whom

| Source | What to take |
|---|---|
| [vllm.cpp](https://github.com/localai-org/vllm.cpp), [MANIFESTO](https://raw.githubusercontent.com/localai-org/vllm.cpp/HEAD/MANIFESTO.md), [why it exists](https://mudler.pm/posts/2026/08/13/why-vllm.cpp-exists/) | Token-exact gate vs a pinned vLLM with near-tie handling. Status labels. Append-only C ABI. Release archives with provenance. Its gaps (sm75, Windows, discrete AMD, readability). Its graph-vs-async bug #323. |
| [vLLM MRV2 design](https://docs.vllm.ai/en/latest/design/model_runner_v2/) + [blog](https://vllm.ai/blog/2026-03-24-mrv2) | State rows, staged writes, the pinned-buffer race, stateless RNG, why dummy_run drifted. |
| [vLLM async_scheduler.py](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/core/sched/async_scheduler.py), [#27679](https://github.com/vllm-project/vllm/issues/27679) | The placeholder pattern and the list of features that broke when async went default-on. |
| [vLLM CUDA graphs doc](https://docs.vllm.ai/en/latest/design/cuda_graphs/) | FULL vs PIECEWISE dispatch and fallback. |
| [vLLM release notes 2026](https://github.com/vllm-project/vllm/releases) | Scheduler bug classes to turn into tests. |
| [vLLM KV offload](https://vllm.ai/blog/2026-01-08-kv-offloading-connector), [FP8 KV](https://vllm.ai/blog/2026-04-22-fp8-kvcache), [ROCm backends](https://vllm.ai/blog/2026-02-27-rocm-attention-backend) | Block layout, quantized-KV traps, the AMD kernel gap. |
| [vLLM quality blog](https://vllm.ai/blog/2026-07-16-keeping-vllm-production-quality) | Release train with three gates and auto-revert. |
| [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm), [mini-sglang](https://github.com/sgl-project/mini-sglang), [LMSYS blog](https://www.lmsys.org/blog/2025-12-17-minisgl) | A size budget as the product. A public benchmark workload. Ablation flags. |
| [RyanXiaoo/infer](https://github.com/RyanXiaoo/infer) | NaN poison, canaries, `--selftest` mutants, clock-stamped bench records, the host-overhead finding. |
| [AarnavNoble/llm-engine](https://github.com/AarnavNoble/llm-engine) | Ratios, per-instance rows, CI tying doc numbers to data, publishing results that contradicted predictions. |
| [JayeshNikam36/cuda-llm-engine](https://github.com/JayeshNikam36/cuda-llm-engine) | Layered correctness ladder. An honest table that reports losing to vLLM. |
| [MarcVivas/llm-inference](https://github.com/MarcVivas/llm-inference), [microLLM-rocm](https://github.com/walkinglabs/microLLM-rocm) | RDNA2 HIP decode tricks. CMake package. A 300+ entry optimisation log. |
| [tiny-vllm](https://github.com/jmaczan/tiny-vllm), [samir-vllm](https://github.com/samir-sarwar/samir-vllm), [yalm](https://andrewkchan.dev/posts/yalm.html), [llm.c](https://raw.githubusercontent.com/karpathy/llm.c/master/README.md) | Course-style write-ups. The progression narrative. A CPU reference as oracle. |
| [llama.cpp hip-quality-check](https://github.com/ggml-org/llama.cpp/blob/master/.github/workflows/hip-quality-check.yml), [test-backend-ops](https://github.com/ggml-org/llama.cpp/blob/master/tests/test-backend-ops.cpp), [ops.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) | GPU-less ROCm CI. NMSE tolerances. A generated support matrix. |
| [llama.cpp multi-GPU](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/multi-gpu.md), [MoE offload guide](https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide) | Layer split, `--fit`, CPU expert placement. |
| [Marlin sm75 PR](https://github.com/vllm-project/vllm/pull/29901), [Marlin paper](https://arxiv.org/abs/2408.11743) | INT4 on T4. |
| [FlashInfer ROCm](https://github.com/AMD-Ecosystem/flashinfer), [HipKittens](https://arxiv.org/abs/2511.08083) | AMD fast attention without Python. |
| [Thinking Machines nondeterminism](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) | Batch-invariant kernels. |
| [TRT-LLM KV docs](https://nvidia.github.io/TensorRT-LLM/1.2.0/features/kvcache.html), [overlap](https://nvidia.github.io/TensorRT-LLM/1.2.0rc5/features/overlap-scheduler.html) | Partial reuse, retention priority, loop order. |
| [SuffixDecoding](https://arxiv.org/pdf/2411.04975), [XGrammar](https://xgrammar.mlc.ai/docs/using_xgrammar/engine_integration.html), [llguidance](https://github.com/guidance-ai/llguidance) | Cheap speculation. Grammar integration protocol. |
| [fastsafetensors](https://arxiv.org/html/2505.23072v1), [NCCL graphs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html), [LMDeploy comm](https://github.com/InternLM/lmdeploy/tree/main/src/turbomind/comm) | Big-model loading and the multi-rank design. |
| [GIE protocol](https://raw.githubusercontent.com/kubernetes-sigs/gateway-api-inference-extension/main/docs/proposals/003-model-server-protocol/README.md), [Dynamo shutdown](https://docs.nvidia.com/dynamo/knowledge-base/concepts/fault-tolerance/graceful-shutdown-architecture), [llm-d autoscaling](https://llm-d.ai/docs/well-lit-paths/foundations/workload-autoscaling) | What Kubernetes needs from an engine. |
| [llama.cpp Anthropic API](https://huggingface.co/blog/ggml-org/anthropic-messages-api-in-llamacpp), [Open Responses](https://www.openresponses.org/llms.txt) | Agent-era API layers with tests. |
| [LLVM AI policy](https://llvm.org/docs/AIToolPolicy.html), [kernel coding assistants](https://docs.kernel.org/next/process/coding-assistants.html), [OpenSSF criteria](https://www.bestpractices.dev/en/criteria/0), [Scorecard](https://github.com/ossf/scorecard) | Project governance and trust signals. |
| [Sakana reward-hack episode](https://jack-clark.net/2025/02/24/import-ai-401-cheating-reasoning-models-better-cuda-kernels-via-ai-life-models/), [replication](https://arxiv.org/pdf/2510.03760) | Why agent-written kernels need harnesses the agent cannot edit. |
| [Claude Code best practices](https://code.claude.com/docs/en/best-practices) | Short CLAUDE.md. Hard rules as hooks and CI. |

## 8. Disagreements and open questions

| Topic | Positions | Resolution |
|---|---|---|
| **Overlap scheduling timing** | The architecture angle wants async design rules as P0. The memory angle keeps it at M4 with a fallback rule. The plan angle says no design until a profile justifies it. | Build the **seam** now (depth knob, placeholders, state rows). It costs little. Ship depth 2 at CP5 only if the A/B wins. |
| **Doc growth vs new requirements** | Most angles add FRs and NFRs. The plan angle says shrink the docs. | Record changes as short decisions and ADR amendments plus issues. Do not grow the PRD. |
| **When to go public** | Open-source angle: first M1 commit. Peer angle: end of M1. Plan angle: first token. | Go public at the first token (CP1). Community files land just before. |
| **Hardening timing** | The open-source angle wants Scorecard, the badge and SECURITY.md at M1. The plan angle moves SBOM, repro builds and similar to late. | Cheap trust signals (SECURITY, CONTRIBUTING, Scorecard, ASan, pinned deps, bounded parser) go early. SBOM, repro builds, soak and worker mode go to CP5. |
| **Spec decoding** | Memory angle: Should at M4. Peer angle: first v1.x item. | Reserve the seam now and make it the first v1.x item. Pull it into CP5 only if the schedule holds. |
| **Tools and structured output** | Ops angle: Must at M4. Memory angle: Should. Plan angle: trim. | JSON schema plus one tool family in CP5 (pre-1.0), after v0.1. |
| **Hybrid linear attention (Qwen3.5)** | Peer angle: bring forward. Plan angle: trim. | Add only the `State` layer design test at CP2-CP4. The GDN path goes to v1.x. Llama.cpp HEAD-only support for Qwen3.5 is unverified. |
| **KV layout** | Memory angle: all-layer contiguous block. Kernels angle: backend-owned layout. | Both apply. The page table is common, and the backend owns the bytes inside a block. Whether FlashInfer accepts the layer stride is **unverified**; if not, record the trade-off on that path. |
| **Deferred physical free** | One angle says a single stream removes the need. Another adds a deferred-free test. | Both stand. The rule applies only to host-written buffers, the D2H stream and future swap. Keep the test. |
| **TP on PCIe** | Field reports disagree. TP=2 lost to replicas on 3090s but won on L40S. | Measure on Kaggle 2xT4 before building TP. Layer split comes first. |
| **vllm.cpp repo location** | Cited as both mudler/ and localai-org/. | It appears to have moved to localai-org. Both links resolve. |

**Unverified or weakly supported items:**
- Codex CLI removing the chat wire API (secondary sources only).
- The `kaggle-vllm` package.
- Whether Salad exposes ROCm.
- Which Kubernetes version made `preStop.sleep` stable (1.32 vs 1.34).
- cp.async being sm80+.
- ncu being blocked on Kaggle.
- nano-vllm and mini-sglang running on sm75.
- vLLM's 2.6x graph claim.
- A native HIP W4A16 PR in vLLM.
- Dynamo's priority sign convention.
- The AMD credit amount ($50 vs $100).
- CuTe DSL AOT producing C++-callable output.
- Exact GitHub GPU runner availability on ULIE's plan tier.
- RX 7900 XTX rental prices.
- Week estimates in Section 6.

## 9. Sources

- https://github.com/localai-org/vllm.cpp
- https://github.com/mudler/vllm.cpp
- https://raw.githubusercontent.com/localai-org/vllm.cpp/HEAD/MANIFESTO.md
- https://raw.githubusercontent.com/localai-org/vllm.cpp/HEAD/docs/BUILD.md
- https://raw.githubusercontent.com/localai-org/vllm.cpp/HEAD/CONTRIBUTING.md
- https://raw.githubusercontent.com/localai-org/vllm.cpp/HEAD/README.md
- https://raw.githubusercontent.com/mudler/vllm.cpp/main/AGENTS.md
- https://github.com/mudler/vllm.cpp/releases/tag/v0.0.2
- https://mudler.pm/posts/2026/08/13/why-vllm.cpp-exists/
- https://localai.io/blog/why-we-write-our-own-engines/
- https://github.com/GeeeekExplorer/nano-vllm
- https://github.com/sgl-project/mini-sglang
- https://www.lmsys.org/blog/2025-12-17-minisgl
- https://github.com/jmaczan/tiny-vllm
- https://github.com/samir-sarwar/samir-vllm
- https://github.com/RyanXiaoo/infer
- https://github.com/AarnavNoble/llm-engine
- https://github.com/JayeshNikam36/cuda-llm-engine
- https://github.com/MarcVivas/llm-inference
- https://github.com/walkinglabs/microLLM-rocm
- https://andrewkchan.dev/posts/yalm.html
- https://raw.githubusercontent.com/karpathy/llm.c/master/README.md
- https://arxiv.org/pdf/2509.12211
- https://vllm.ai/blog/2026-03-24-mrv2
- https://docs.vllm.ai/en/latest/design/model_runner_v2/
- https://docs.vllm.ai/en/latest/design/cuda_graphs/
- https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/core/sched/async_scheduler.py
- https://github.com/vllm-project/vllm/issues/27679
- https://leeon-k.github.io/assets/blog/2026-04-14_scheduler-overlap/
- https://nvidia.github.io/TensorRT-LLM/1.2.0rc5/features/overlap-scheduler.html
- https://nvidia.github.io/TensorRT-LLM/latest/legacy/tensorrt-backend-removal.html
- https://nvidia.github.io/TensorRT-LLM/1.2.0/features/kvcache.html
- https://ericlbuehler.github.io/mistral.rs/developer/architecture/
- https://discuss.vllm.ai/t/v1-engine-child-process-dies-unnoticed-check-health-is-a-no-op/856
- https://huggingface.co/docs/tokenizers/v0.23.2/api/decoders
- https://docs.vllm.ai/en/latest/features/batch_invariance/
- https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- https://rocm.docs.amd.com/projects/HIP/en/latest/hip-7-changes.html
- https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/common.cuh
- https://github.com/vllm-project/vllm/pull/20330
- https://github.com/ggml-org/llama.cpp/blob/master/.github/workflows/hip-quality-check.yml
- https://github.com/ggml-org/llama.cpp/blob/master/tests/test-backend-ops.cpp
- https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md
- https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn-mma-f16.cuh
- https://arxiv.org/abs/2601.00227
- https://github.com/AMD-Ecosystem/flashinfer
- https://arxiv.org/abs/2511.08083
- https://vllm.ai/blog/2026-02-27-rocm-attention-backend
- https://vllm.ai/blog/2026-04-22-fp8-kvcache
- https://vllm.ai/blog/2026-01-08-kv-offloading-connector
- https://flashinfer.ai/2024/02/02/introduce-flashinfer.html
- https://docs.vllm.ai/en/latest/api/vllm/compilation/passes/fusion/qk_norm_rope_kvcache_fusion/
- https://vast.ai/pricing/gpu/RX-7900-XTX
- https://github.com/vllm-project/vllm/releases
- https://github.com/vllm-project/vllm/releases/tag/v0.30.0
- https://github.com/vllm-project/vllm/releases/tag/v0.31.0
- https://github.com/vllm-project/vllm/releases/tag/v0.34.0
- https://arxiv.org/pdf/2602.01518
- https://arxiv.org/html/2403.02310v3
- https://arxiv.org/pdf/2411.04975
- https://xgrammar.mlc.ai/docs/using_xgrammar/engine_integration.html
- https://github.com/guidance-ai/llguidance
- https://github.com/vllm-project/vllm/pull/29901
- https://arxiv.org/abs/2408.11743
- https://raw.githubusercontent.com/vllm-project/vllm/main/docs/features/quantization/README.md
- https://www.runpod.io/pricing
- https://developer.nvidia.com/blog/introducing-grouped-gemm-apis-in-cublas-and-more-performance-updates
- https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide
- https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/multi-gpu.md
- https://docs.vllm.ai/en/v0.17.0/api/vllm/distributed/device_communicators/all_reduce_utils/
- https://arxiv.org/pdf/2505.11329
- https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html
- https://github.com/InternLM/lmdeploy/tree/main/src/turbomind/comm
- https://arxiv.org/html/2505.23072v1
- https://vllm.ai/blog/gpt-oss
- https://raw.githubusercontent.com/kubernetes-sigs/gateway-api-inference-extension/main/docs/proposals/003-model-server-protocol/README.md
- https://docs.nvidia.com/dynamo/latest/user-guides/fault-tolerance/graceful-shutdown
- https://docs.nvidia.com/dynamo/knowledge-base/concepts/fault-tolerance/graceful-shutdown-architecture
- https://docs.nvidia.com/dynamo/v1.3.0/integrations/kv-cache-integrations/kv-events-for-custom-engines.md
- https://llm-d.ai/docs/well-lit-paths/foundations/workload-autoscaling
- https://access.redhat.com/security/cve/cve-2026-43632
- https://access.redhat.com/security/cve/CVE-2026-43631
- https://access.redhat.com/security/cve/CVE-2026-107183
- https://access.redhat.com/security/cve/CVE-2026-105759
- https://nvd.nist.gov/vuln/detail/CVE-2026-27940
- https://nvd.nist.gov/vuln/detail/CVE-2026-33298
- https://raw.githubusercontent.com/open-telemetry/semantic-conventions-genai/main/docs/gen-ai/gen-ai-metrics.md
- https://aigateway.envoyproxy.io/docs/capabilities/traffic/usage-based-ratelimiting
- https://huggingface.co/blog/ggml-org/anthropic-messages-api-in-llamacpp
- https://www.openresponses.org/llms.txt
- https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/AGENTS.md
- https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/CONTRIBUTING.md
- https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/SECURITY.md
- https://raw.githubusercontent.com/vllm-project/vllm/HEAD/SECURITY.md
- https://github.com/vllm-project/vllm/tree/main/.github/ISSUE_TEMPLATE
- https://raw.githubusercontent.com/sgl-project/sglang/HEAD/.github/MAINTAINER.md
- https://llvm.org/docs/AIToolPolicy.html
- https://docs.kernel.org/next/process/coding-assistants.html
- https://www.bestpractices.dev/en/criteria/0
- https://github.com/ossf/scorecard
- https://github.blog/changelog/2025-10-28-immutable-releases-are-now-generally-available/
- https://vllm.ai/blog/2026-07-16-keeping-vllm-production-quality
- https://huggingface.co/blog/github-ci-hf-jobs
- https://modal.com/pricing
- https://www.amd.com/en/developer/resources/technical-articles/2026/how-to-claim-amd-cloud-credits.html
- https://github.com/SemiAnalysisAI/InferenceX
- https://docs.brew.sh/Acceptable-Formulae
- https://jack-clark.net/2025/02/24/import-ai-401-cheating-reasoning-models-better-cuda-kernels-via-ai-life-models/
- https://arxiv.org/pdf/2510.03760
- https://code.claude.com/docs/en/best-practices
