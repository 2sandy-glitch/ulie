# Engine teardown: ONNX Runtime

**Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Study:** Execution providers, graph optimization, operator support, hardware abstraction, onnxruntime-genai for LLMs, KV handling · **Reference for:** Cross-platform runtime architecture · **Settles (evidence for):** R1, R2, R4, R5

## Plain-English summary
- ONNX Runtime (ORT) is Microsoft's general model runner. It takes a whole model graph and hands
  pieces of it to "execution providers" (EPs): one per hardware type (CUDA, TensorRT, OpenVINO,
  QNN, CoreML, CPU, and others). This is the design the brief points to for our backend layer.
- The core trick is simple: each EP answers "which nodes of this graph can you run?"
  (`GetCapability`). ORT gives those nodes to the EP and the rest go to the next EP in the list,
  ending at the CPU.
- Even Microsoft finds breadth expensive. In 2025-2026 the ROCm EP was removed, the Arm Compute
  Library EP was removed, DirectML went to "sustained engineering" (bug fixes only), and CUDA,
  OpenVINO and TensorRT-RTX moved out of the core into separately shipped plugins.
- ORT reuses vendor libraries everywhere (cuBLAS, cuDNN, TensorRT, OpenVINO, MIGraphX, QNN). It
  only writes its own kernels for LLM-specific ops (grouped-query attention, 4-bit matmul, paged
  attention). That matches our earlier decision D7, not "all kernels from scratch".
- For LLMs, ORT has a separate library, onnxruntime-genai. It runs the token loop, sampling and
  the KV cache. Its KV cache was a fixed buffer sized to the maximum length per sequence; paged
  attention for continuous batching arrived only recently, and only on CUDA and WebGPU.
- Lesson: a graph runner with KV as graph inputs and outputs fits LLM serving badly. The KV cache
  and scheduler should belong to our runtime, not to the backend. That supports a dedicated KV
  manager above an op-level backend.
- My recommendations: keep a C++ core with a C ABI and optional Python bindings (R1); libraries
  for GEMM, own kernels for LLM ops, with a library fallback per op (R2); CUDA first, AMD later
  behind the same interface (R4); a narrow v1 platform list with a plugin boundary for later
  vendors (R5).

## Questions
1. How is ORT built: repo, licence, release rhythm, versions as of today?
2. How does the execution provider (EP) model work: capability query, partitioning, fallback,
   memory, data transfer, plugins?
3. What is the state of each EP we care about: CUDA, TensorRT, ROCm/MIGraphX, OpenVINO,
   DirectML, QNN, CoreML, CPU?
4. What does graph optimisation do, and does it matter for LLMs?
5. How does ORT run LLMs (onnxruntime-genai)? How does it handle the KV cache and batching?
6. What does this teach us about a backend abstraction for tinyserve?
7. What evidence does ORT give on R1 (language), R2 (own kernels), R4 (AMD at start), R5
   (platform scope)?

## Sources
Primary (official docs and package indexes), all checked 2026-11-24:
- [S1] ORT execution providers overview: https://onnxruntime.ai/docs/execution-providers/
- [S2] Plugin EP development guide: https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries/development.html
- [S3] Plugin EP usage guide: https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries/usage.html
- [S4] CUDA EP: https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
- [S5] TensorRT EP: https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html
- [S6] ROCm EP (deprecated; **removed in ORT 1.23**, correction 2026-11-27): https://onnxruntime.ai/docs/execution-providers/ROCm-ExecutionProvider.html
- [S7] MIGraphX EP: https://onnxruntime.ai/docs/execution-providers/MIGraphX-ExecutionProvider.html
- [S8] OpenVINO EP: https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html
- [S9] DirectML EP: https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html
- [S10] QNN EP: https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html
- [S11] CoreML EP: https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html
- [S12] Graph optimisations: https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html
- [S13] onnxruntime-genai overview: https://onnxruntime.ai/docs/genai/
- [S14] genai_config reference: https://onnxruntime.ai/docs/genai/reference/config.html
- [S15] past/present buffer sharing: https://onnxruntime.ai/docs/genai/howto/past-present-share-buffer.html
- [S16] PyPI onnxruntime: https://pypi.org/project/onnxruntime/
- [S17] PyPI onnxruntime-genai: https://pypi.org/project/onnxruntime-genai/
- [S18] ORT roadmap page: https://onnxruntime.ai/roadmap
- [S19] KleidiAI in ORT: https://onnxruntime.ai/docs/performance/kleidiai/
- [S20] Windows ML supported EPs: https://learn.microsoft.com/windows/ai/new-windows-ml/supported-execution-providers
- [S21] genai install page: https://onnxruntime.ai/docs/genai/howto/install.html

Secondary (release-note mirrors and PRs; GitHub pages could not be fetched directly today, so these
are marked where used):
- [S22] v1.31.0 notes mirror: https://newreleases.io/project/github/microsoft/onnxruntime/release/v1.31.0
- [S23] 1.32.0 notes mirror: https://newreleases.io/project/pypi/onnxruntime/release/1.32.0
- [S24] CUDA plugin EP v0.1.0 notes mirror: https://newreleases.io/project/github/microsoft/onnxruntime/release/plugin-ep-cuda%2Fv0.1.0
- [S25] CUDA PagedAttention PR #29912: https://github.com/microsoft/onnxruntime/pull/29912
- [S26] Microsoft ISE blog, ORT-GenAI vs llama.cpp (May 2025): https://devblogs.microsoft.com/ise/running-rag-onnxruntime-genai
- [S27] NVIDIA Model Optimizer, ORT deployment: https://nvidia.github.io/Model-Optimizer/deployment/2_onnxruntime.html

## Findings

### Facts
| Item | Value | Source |
|---|---|---|
| Latest ORT | 1.32.0, released 13 Nov 2026 | [S16] (checked 2026-11-24) |
| Licence | MIT (ORT and onnxruntime-genai) | [S16], [S17] (checked 2026-11-24) |
| Python | 3.11 to 3.14 wheels | [S16] (checked 2026-11-24) |
| Release rhythm | Monthly majors since 2026 (was quarterly) | [S18] (checked 2026-11-24); the roadmap page itself is stale (still shows 1.25/1.26) |
| Latest onnxruntime-genai | 0.20.0, released 14 Nov 2026; generate() API still labelled "preview" | [S17], [S13] (checked 2026-11-24) |
| Language split | Core in C++, stable C API, bindings for Python, C#, Java, JS, Objective-C | Bindings: [S1]; exact split unverified (GitHub API rate-limited today) |
| CUDA in default GPU wheels | CUDA 13.0 + cuDNN 9 from 1.27 on; CUDA 12.8 packages also exist | [S4] (checked 2026-11-24) |

Docs drift: several official pages lag the code (the TensorRT page still lists 1.22 as newest,
the QNN page "QNN 2.22", the install page omits OpenVINO/QNN/WebGPU genai packages). Treat the
release notes as the truth and the docs as a guide.

### Architecture: how a request flows
```
 ONNX model file
      │  load + Basic graph optimisations (all EPs)            [S12]
      ▼
 Graph partitioner ── asks each EP in priority order: GetCapability()
      │                 "which nodes / subgraphs can you run?"  [S1][S2]
      ▼
 Per-EP subgraphs ── kernel EPs: one kernel per node (CPU, CUDA)
      │             compiling EPs: Compile() a fused subgraph (TensorRT, OpenVINO, QNN, CoreML)
      │  + Extended/Layout optimisations after partitioning     [S12]
      ▼
 Session.Run(): executes nodes in order; inserts copies when two
 neighbouring nodes live on different memory devices           [S2]
```
- **Priority list.** "The list of providers is ordered by Priority." A node runs on CUDA "if
  capable, otherwise execute using CPUExecutionProvider" [S1]. Fallback to CPU is the default
  behaviour. ORT has a session option to forbid CPU fallback
  (`session.disable_cpu_ep_fallback`), from memory, unverified today.
- **Two kinds of EP** [S2]:
  - *Kernel EPs* register a kernel per operator (`GetKernelRegistry`). CPU and CUDA work this way.
  - *Compiling EPs* take a whole subgraph and `Compile` it into their own engine. TensorRT,
    OpenVINO, QNN, CoreML and MIGraphX work this way. "In ORT 1.23, these were required functions
    because only compiling EPs were supported" in plugins [S2].
- **Hardware objects** in the plugin API [S2]:

| Object | Meaning |
|---|---|
| `OrtHardwareDevice` | A physical CPU, GPU or NPU |
| `OrtEpDevice` | "a pairing of an EP and hardware device that can run a model or model subgraph" |
| `OrtMemoryDevice` | Which memory an allocation lives in; "used to determine when data transfer is required" |
| `OrtDataTransferImpl` | Copies between the EP's device and CPU |
| Sync stream | Optional per-device stream (`CreateSyncStreamForDevice`) |
| `OrtEpFactory` | Creates EPs, lists supported devices, vendor id, version |

- **Plugin EPs.** An EP can be a shared library exporting `CreateEpFactories()` and
  `ReleaseEpFactory()`, registered at run time with `RegisterExecutionProviderLibrary` [S2][S3].
  Every function table carries `ort_version_supported`, so old plugins keep working with newer
  cores. The app can pick devices by policy (for example `PREFER_NPU`) or a custom delegate [S3].
  Caveat from the 1.31 notes: core and plugin must share the same contrib-op schemas, or
  mismatches "can cause incorrect execution or crashes" [S22, secondary].
- **Precompiled engines (EPContext).** Compiling EPs can save their compiled engine into an ONNX
  wrapper so start-up skips compilation. The TensorRT page's example: about 384 s with no cache,
  42 s with a timing cache, 9 s with an engine cache, 1.9 s with an embedded engine [S5].

### Execution providers we care about
| EP | Kind | Status (checked 2026-11-24) | Notes for us | Source |
|---|---|---|---|---|
| CPU (MLAS) | Kernel | Default, always present | Own MLAS kernels; KleidiAI micro-kernels on Arm (SME2 only, else Neon); int4 `MatMulNBits` | [S1], [S19] |
| oneDNN, XNNPACK | Kernel | Listed | Optional CPU EPs | [S1] |
| CUDA | Kernel | Moved to a **separately packaged plugin** (`onnxruntime-ep-cuda`); plugin v0.4.0 pairs with ORT 1.32 and was promoted to the default CUDA provider | All new LLM ops land here first (paged attention, QMoE, speculative XQA) | [S24], [S23] secondary; [S4] |
| TensorRT | Compiling | Supported; falls back to CUDA/CPU for unsupported subgraphs | Slow first build, needs shape profiles; engine cache helps | [S5] |
| TensorRT RTX | Compiling | Plugin only; in-tree sources removed in 1.32 | Consumer RTX / Windows path | [S23] secondary |
| ROCm | Kernel | **Removed since 1.23**; "Please Migrate your applications to use the MIGraphX Execution Provider" | AMD's own path was dropped | [S6] |
| MIGraphX | Compiling | Supported; wheels hosted by AMD (repo.radeon.com); newest row ORT 1.23.2 + ROCm 7.2.1; Linux wheels only | AMD path lags core by many releases | [S7] |
| OpenVINO | Compiling | Built-in EP **deprecated**; plugin `onnxruntime-ep-openvino` recommended; Intel CPU/GPU/NPU; latest docs row ORT 1.24.1 + OpenVINO 2025.4.1 | Maintained by Intel | [S8] |
| DirectML | Kernel-ish | "Sustained engineering"; one `Run` per session at a time; no memory-pattern or parallel execution | Windows feature work moved to Windows ML | [S9] |
| QNN | Compiling | Supported; HTP (NPU) needs quantised models; Windows ARM64 / Android | Not rentable for us | [S10] |
| CoreML | Compiling | Supported; macOS 10.15+/iOS 13+; added to device-based EP selection in 1.31 (NPU via `PREFER_NPU`) | Apple Neural Engine path | [S11], [S22] secondary |
| WebGPU | Kernel | Plugin v0.6.0; active LLM work (paged attention, quantised MoE) | Microsoft's newer cross-vendor GPU path | [S22], [S23] secondary |
| Arm Compute Library | Kernel | Deprecated 1.31, **removed 1.32** | — | [S22], [S23] secondary |

On Windows, Windows ML now downloads vendor EPs (MIGraphX, NvTensorRtRtx, OpenVINO, QNN, VitisAI)
through the OS; the ORT shipped with it bundles only CPU and DirectML [S20].

**What the table says:** in 2025-2026 ORT moved from "one repo builds all EPs" to "core plus
vendor-owned plugins". The EPs that survived well are the ones a vendor maintains (Intel for
OpenVINO, AMD for MIGraphX, NVIDIA for TensorRT RTX, Qualcomm for QNN). Two EPs died in two
years (ROCm, ACL), one froze (DirectML).

### Graph optimisation
| Level | What it does | Applies to | Source |
|---|---|---|---|
| Basic | Constant folding, remove Identity/Dropout/redundant Slice, simple Conv fusions | All EPs (runs before partitioning) | [S12] |
| Extended | GELU, LayerNorm, Attention, SkipLayerNorm, BiasGELU fusions; MatMul+Add | CPU, CUDA (ROCm) only | [S12] |
| Layout | NCHWc layout | CPU only | [S12] |
| All | Everything | — | [S12] |

Offline mode saves the optimised model, but it is then tied to the EPs and CPU features of the
machine that made it [S12]. For LLMs this matters less than it sounds. The genai model builder
emits graphs that already use fused contrib ops (`GroupQueryAttention`, `MatMulNBits`), so the
important "fusions" are done at export time, by hand, per architecture. A generic graph
optimiser does not find FlashAttention by itself.

### Operators for LLMs (contrib ops, `com.microsoft` domain)
- **GroupQueryAttention (GQA):** attention with RoPE and KV cache inputs (`past_key`,
  `past_value`, `seqlens_k`, `total_sequence_length`). The meaning of `seqlens_k` has changed
  between versions, and 1.32 added an optional `query_seqlens` input and right-padded chunked
  prefill [S23, secondary; commit mirrors]. Feature support differs per EP (for example WebNN
  needs static shapes) — unverified detail from commit messages.
- **MatMulNBits:** block-wise 4-bit (and 8-bit, 2-bit) weight-only matmul on CPU, CUDA, WebGPU.
- **PagedAttention:** ORT's continuous-batching attention op. PR #29912 (CUDA) says it handled
  only FP16/BF16 caches and lacked a paged decode kernel; the PR adds quantised KV and an
  XQA-based decode path, measured through onnxruntime-genai on gpt-oss-20b / H200 [S25,
  secondary]. WebGPU gained a paged kernel in phases (gather to scratch, then direct paged
  decode) [S23, secondary].
- **Others added in 2026:** QMoE (quantised MoE), GatedDeltaNet (linear attention), sparse
  attention, speculative-decoding state ops [S22], [S23] (secondary).

The pattern: every new architecture needs new hand-written contrib ops on each EP. "Model
agnostic through ONNX" holds only for the models whose ops exist on your EP.

### onnxruntime-genai: the LLM layer
What it does: "provides the generative AI loop for ONNX models": tokenisation, inference, logits
processing, search and sampling, KV cache management; greedy/beam search, top-p/top-k,
repetition penalty, chat templates, structured output for tool calling [S13]. LoRA adapters use
a `.onnx_adapter` flatbuffer format [S13].

KV cache handling [S14][S15]:
- The KV cache tensors are **graph inputs and outputs** (`past_key_values.%d.key` →
  `present.%d.key`).
- With `past_present_share_buffer = true`, past and present "point to the same memory block",
  sized `batch × kv_heads × max_length × head_size` per layer. "`max_length` determines how much
  memory is allocated for the KV cache." Their example (batch 1, 8 KV heads, 4096, head 128) is
  stated as 4 GB.
- With it false, present buffers "are re-allocated before every forward pass … and copied to the
  past KV cache buffers" (needed for beam search).
- Sliding-window models have `window_size` and `slide_key_value_cache` options.

So the classic design reserves the full `max_length` per sequence up front: exactly the waste
PagedAttention was invented to remove. Paged KV for continuous batching is new and only on CUDA
and WebGPU (see above). Request-level continuous batching inside genai: I could not confirm its
status from official docs (unverified); the PR text implies an "Engine" in genai drives it.

Other practical facts:
- Models are exported per EP: "a model exported for CUDA generally won't run on DirectML, and
  vice versa" [S27]. Format portability does not mean backend portability (the brief's own point).
- Packages: separate wheels per EP (`onnxruntime-genai`, `-cuda`, `-directml`), install only one
  per environment [S21].
- Speed claim (vendor blog): Phi-3 Mini on one A100, batch 1, about 137 tok/s for ORT-GenAI vs
  about 109 tok/s for llama.cpp [S26]. Microsoft-authored, single stream, not a serving test.

### What it does well / its limits
| Does well | Limits |
|---|---|
| Clean separation: graph runner vs hardware (EPs); same API on every EP [S1] | Graph-level abstraction: KV cache, batching and scheduling sit awkwardly outside the graph |
| Capability query + partition + automatic copies between devices | Silent CPU fallback by default can hide a slow or wrong path |
| Stable, versioned C ABI; plugins shipped and updated by vendors [S2] | Core/plugin version skew can crash [S22] |
| Reuses best vendor engines (TensorRT, OpenVINO, QNN, MIGraphX) | Compile EPs need static or bounded shapes and slow first builds [S5] |
| Very wide platform reach (Windows, mobile, web) | EP churn: ROCm, ACL removed; DirectML frozen; docs lag code |
| Strong CPU int4 path (MLAS, KleidiAI) | New LLM architectures need new contrib ops per EP; models exported per EP |

### Hands-on
Not run yet (no GPU in this research pass). Plan, all on free hardware:

| Step | Where | What | Measure |
|---|---|---|---|
| 1 | Local CPU (6 cores, 14 GB) | `pip install onnxruntime-genai`; build Qwen2.5-0.5B-Instruct int4 with the genai model builder; run the chat example | Tokens/s prefill and decode, peak RAM, model build time |
| 2 | Kaggle/Colab T4 | `onnxruntime-genai-cuda`, same model fp16 and int4 | TTFT, TPOT at batch 1, VRAM at `max_length` 2048 vs 8192 (shows the static KV cost) |
| 3 | Same T4 | Concurrency 1/4/16 if the genai engine supports it; otherwise record that it does not | Throughput vs concurrency |

Risk for step 2: default GPU wheels target CUDA 13 [S4]. CUDA 13 dropped pre-Turing GPUs but
keeps sm_75 (T4) — inferred from NVIDIA's "removing offline compilation for architectures before
compute capability 7.5" wording (https://developer.nvidia.com/blog/?p=102958, checked 2026-11-24).
CUDA 13 needs a recent driver; the Kaggle/Colab driver version is unverified. If it is too old,
use the CUDA 12.8 packages [S4]. Follow the [benchmark protocol](../../design-history/benchmarking.md).

## Options

### Lessons for a backend abstraction (what to copy, what not to)
| ORT idea | Copy? | How it maps to tinyserve |
|---|---|---|
| Capability query (`GetCapability`) | Yes, at op level | `Backend::supports(op, dtype, shape_class)` so the model runner knows before running, and start-up can print exactly what is unsupported |
| Ordered EP list with silent CPU fallback | **No** | The brief and BC-5 say no silent fallback. Fallback only with an explicit flag, logged |
| Separate device / memory device / allocator / data transfer / stream objects | Yes | Split `DeviceInfo`, `Allocator`, `copy()`, `Stream` in the interface; this is what lets KV pools and host↔device copies be backend-neutral |
| Kernel EPs vs compiling EPs | Partly | Our op-level backend = kernel EP. Graph compilers (TensorRT, OpenVINO, QNN) do not fit an op-level interface; if ever wanted, add them as a separate "whole-model delegate" kind, not by bending the op interface |
| Versioned C ABI, `ort_version_supported` in every table | Later | v1: in-tree backends, C++ interface. Keep the interface small and versioned so a C ABI plugin boundary can come in phase 4 |
| Plugins owned by vendors | Not applicable now | We have no vendors; but it explains how ORT affords breadth |
| EPContext / engine cache | Yes, small | Cache autotune results / compiled graphs (CUDA graphs are per-process; autotune tables can be cached on disk) |
| Device enumeration + selection policy | Yes, simple | Detect devices at start-up (BC-1); `--device` chooses; no automatic "prefer NPU" magic |
| KV cache as graph inputs/outputs | **No** | KV is owned by the runtime's KV manager; backends get a `KvView` (block table + pools). ORT had to retrofit PagedAttention for this reason |
| Hand-written fused ops per architecture (GQA, MatMulNBits) | Yes | Same as our plan: model code calls fused ops; backends implement them |

### R1: core language
| Option | Evidence from ORT | Effort | Learning value |
|---|---|---|---|
| A. All C++, no Python at run time (D6) | ORT's core and genai core are C++ with a C API; Python is a thin binding. Works for deployment everywhere (Windows, mobile, web) | High | High |
| B. C++ core + C ABI, optional Python bindings and tools (hybrid, core-first) | Exactly ORT's shape: one native core, bindings on top; Python users `pip install` it | High + small binding cost | High; also shows packaging skill |
| C. Python server + C++ kernels (vLLM-style) | Not ORT's model; ORT shows no evidence either way on the server | Lower | Medium |

### R2: GPU kernels
| Option | Evidence from ORT |
|---|---|
| A. Own kernels for everything | ORT does not do this. Even with a large team it calls cuBLAS/cuDNN and borrows attention kernels (the paged decode path is "XQA-based", an NVIDIA TensorRT-LLM kernel family [S25]) |
| B. Libraries for GEMM, own kernels for LLM-specific ops (D7) | Matches ORT: vendor libs for GEMM/conv, hand-written contrib ops for GQA, MatMulNBits, PagedAttention, QMoE |
| C. Reuse everything (FlashAttention/FlashInfer + cuBLAS) | ORT reuses whole engines (TensorRT) where it can; fastest to build, least learning |

### R4: GPU backends at start
| Option | Evidence from ORT |
|---|---|
| A. NVIDIA + AMD from day one via HIP | Microsoft itself dropped its ROCm EP (removed in 1.23) and pushed AMD users to AMD's own MIGraphX EP, whose wheels lag core by ~9 monthly releases (1.23.2 vs 1.32.0) [S6][S7][S16]. All new LLM ops land on CUDA first |
| B. CUDA first, AMD in phase 4, interface ready | Matches where ORT puts effort; and AMD GPUs are not on Kaggle/Colab free tiers |
| C. CUDA first + "HIP compiles in CI" hedge | Low-cost middle way: keep kernels hipify-clean without promising AMD numbers |

### R5: platform scope
| Option | Evidence from ORT |
|---|---|
| A. NVIDIA, AMD, CPU; Metal later; no Intel GPU/NPU (earlier) | Breadth costs even Microsoft; EPs survive when a vendor maintains them |
| B. Brief's full list (OpenVINO, Metal/MLX, ARM libs, QNN) | ORT reaches this list only with vendor-written plugins, and still dropped ACL. QNN and Apple NPUs cannot be rented by us cheaply |
| C. Narrow v1 (CUDA + CPU), plugin-ready interface, broader list as phase 4+ | Mirrors ORT's own move to a small core + plugins |

## Recommendation

### R1: C++ core with a C ABI; Python only as optional bindings and tools. Confidence: medium.
ORT is strong evidence that a native core plus thin bindings is the shape that reaches every
environment (goal 3). Keep D6's C++ core and single binary. Relax "no Python at run time" to
"Python is never required at run time, but a thin Python binding may exist" (useful for tests and
for showing a `pip install` path). ORT gives no evidence on whether the *HTTP server* should start
in Python; that part of R1 belongs to domains 9 and 10.

### R2: keep D7 (libraries for GEMM, own kernels for LLM ops), plus a library fallback per op. Confidence: medium.
ORT shows the split is what production teams do: vendor libraries for dense math, own code only
for LLM-specific ops, and even then borrowing proven kernels. Our learning goal justifies writing
attention, norms, RoPE and sampling ourselves. To avoid blocking milestones on kernel quality,
the backend should allow one op to be served by a library (for example FlashAttention or
FlashInfer) behind the same interface, and benchmarks should compare own vs library kernels.

### R4: CUDA first; AMD in a later phase behind the same interface. Confidence: medium-high.
Microsoft dropped its own ROCm EP and AMD's replacement lags far behind. One developer with only
rented hardware should not take on the same burden in v1. Keep the interface vendor-neutral (AR-1)
and, cheaply, keep kernels HIP-portable so the AMD backend is a port, not a rewrite.

### R5: narrow v1 (CUDA + CPU); Metal, OpenVINO, Qualcomm as later plugins. Confidence: medium-high.
ORT's breadth comes from vendor-maintained plugins and still churned (ROCm and ACL removed,
DirectML frozen). For tinyserve, list Intel/Apple/NPU as "unsupported in v1, designed for later".
The brief's list stays as the long-term target, reached through a versioned backend boundary.

### Reuse / abstract / build
| Component | Approach | Why |
|---|---|---|
| Backend interface (op-level, capability query, device/memory/stream/copy objects) | **Build** (copy ORT's ideas) | Core of goals 1 and 6; ORT shows the shape; op level, not graph level |
| CPU/GPU fallback policy | **Build** (explicit, never silent) | ORT's silent CPU fallback conflicts with the brief and BC-5 |
| Plugin ABI for out-of-tree backends | **Defer** to phase 4 | ORT needed it for vendor plugins; we have none; keep the interface versioned so it can come later |
| GEMM | **Reuse** cuBLAS(Lt) / CPU BLAS or oneDNN | Same as ORT and D7 |
| LLM ops (attention, RoPE, norms, int4 matmul, sampling) | **Build**, with optional library fallback | Learning goal; ORT also hand-writes these as contrib ops |
| KV cache manager | **Build** (runtime-owned, paged) | ORT's graph-owned static KV is the anti-pattern; it had to retrofit PagedAttention |
| Graph optimiser | **Skip** | Our models are written as op sequences with fused ops; ORT's generic passes add little for LLMs |
| Whole-model delegate to ORT/OpenVINO/TensorRT | **Defer** (maybe never) | Would give Intel/NPU reach cheaply, but bypasses our KV manager and scheduler |
| onnxruntime-genai | **Reuse as a benchmark baseline** only | Easy CPU and T4 comparator; not a dependency |
| ONNX as a model format | **Skip** for v1 | Models are exported per EP and need contrib ops; Safetensors (and maybe GGUF) cover our needs |
| Device detection / selection | **Build** (simple) | BC-1; ORT's policy-based selection is more than we need |
| Compiled-artefact cache (EPContext-like) | **Defer** | Useful once we autotune or compile graphs |

## Impact on the PRD
Requirements to add or change:
- **Architecture, backend interface:** add a capability query (`supports(op, dtype, shape_class)`)
  and split out `Allocator`, `Stream` and data-transfer objects (ORT's
  `OrtMemoryDevice`/`OrtDataTransferImpl` split). Start-up lists unsupported ops by name.
- **Architecture:** state that the backend is op-level and does not own the KV cache; the KV
  manager passes a `KvView` (block tables + pools). Cite ORT's retrofit of PagedAttention.
- **Backends and compatibility:** keep BC-5 (no silent fallback) and note it deliberately
  differs from ORT's default.
- **Backends and compatibility:** mark AMD rows as phase 4 (R4) and Intel/Apple/NPU as "designed
  for, not in v1" (R5), pending domains 1 and 10.
- **Architecture rules:** add "backend interface carries a version number" so a plugin ABI can be
  added later without breaking in-tree backends.
- **Testing and benchmarking:** add onnxruntime-genai as an optional CPU and T4 baseline (cheap to
  run; relevant to R13).
- **Language and build:** allow an optional thin Python binding (R1), never needed at run time.

Risks:
- Op-level interface may not fit future graph compilers (TensorRT, OpenVINO, QNN). Mitigation: a
  separate whole-model delegate kind, deferred.
- Own kernels may be slow for a long time (R2). Mitigation: per-op library fallback and honest
  benchmarks.
- CUDA 13 default wheels vs free-tier GPU drivers (affects baselines and our own builds).

Open questions:
- Does onnxruntime-genai 0.20 support request-level continuous batching on CUDA (status
  unverified)? Hands-on step 3 answers it.
- Is a whole-model delegate backend (ORT/OpenVINO) worth adding in phase 4 for Intel/NPU reach?
- Should the v1 backend interface already be a C ABI, or stay C++ until a second backend exists?
