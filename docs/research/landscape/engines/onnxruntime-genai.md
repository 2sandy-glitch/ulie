# Engine deep dive: ONNX Runtime GenAI

**Status:** researched 2026-11-26 (draft, awaiting owner review) · **Builds on:** the earlier
teardown [../../engines/onnx-runtime.md](../../engines/onnx-runtime.md) (24 Nov 2026). That note
covers ONNX Runtime (ORT) itself: execution providers (EPs), plugin EPs, graph optimisation and
the R1-R5 evidence. This note does not repeat it. It looks only at **onnxruntime-genai**: the
`generate()` API, the model builder, how the KV cache is held, and the new `Engine`.

**How this was read.** GitHub (`github.com/microsoft/...`, raw files, archives, PR pages) returned
HTTP 404 from this machine and from the fetch tool today, so the C++ repo could not be cloned.
Instead I downloaded the official PyPI wheel `onnxruntime_genai-0.20.0` (Linux x86-64, CPython
3.14). The wheel's `__init__.py` says it was built from commit `68745efd083d0cb03b94e7c3f175a918abf428f6`
("@68745ef" below). It contains:
- the **full Python source of the model builder** (`onnxruntime_genai/models/...`), read directly;
- the compiled C++ library `libonnxruntime-genai.so`, read only through its exported symbols
  (`nm -D`) and its error-message strings (`strings`).

Labels used below: **own reading** = I read the code or binary myself, nobody has confirmed it.
**Vendor claim** = a number from Microsoft, Arm or another seller, with no independent check.
**Unverified** = I could not confirm it from a primary source today. Repo paths for the C++ side
are given from the public layout as I remember it and are marked "(path unverified)".

## 1. Plain-English summary
- **What it is.** Microsoft's LLM loop on top of ONNX Runtime. ORT runs one forward pass of a
  graph. onnxruntime-genai ("ORT GenAI") does everything around it: tokenizer, chat template,
  KV cache, sampling, the token loop, LoRA adapters, structured output, speculative decoding.
- **Two halves.** An **offline model builder** (Python) turns a Hugging Face checkpoint into an
  ONNX graph plus a `genai_config.json`, for **one** EP and **one** precision. A **C++ runtime**
  with a C API loads that folder and generates text. Bindings: Python, C#, C/C++, Java.
- **Fusions are done at export time, by hand.** The builder writes graphs that already use ORT
  "contrib" ops: `GroupQueryAttention` (attention + RoPE + KV write), `MatMulNBits` (4/8-bit
  weight-only matmul), `PagedAttention`, `QMoE`. ORT's generic optimiser is not what makes it fast.
- **Classic KV design = one big buffer per sequence.** The KV cache is a graph input and output
  (`past_key_values.N.key` → `present.N.key`). With buffer sharing on, it is reserved for the full
  `max_length` up front. Simple, graph-capture friendly, wasteful for serving.
- **New in 2026: an `Engine` with paged KV.** The 0.20 binary exports `OgaCreateEngine`,
  requests, turns, an event buffer and three schedulers (static, fixed-slot, dynamic batching).
  With `use_paged_attention=true` the builder emits a block-table graph and an
  `engine.dynamic_batching` config (block size, max batch, memory share, token budget, prefix
  cache). This path is **CUDA FP16/BF16 or WebGPU FP16 only**, and the public docs do not
  mention it yet.
- **For ULIE.** Not a dependency and not an input format. Useful as (a) an easy CPU and T4
  **baseline**, (b) a lesson on what happens when KV lives inside a graph, (c) a source of good
  small ideas: config validation, a per-request event stream with usage, a `max_scheduled_tokens`
  budget, a memory-share knob.

**Everyday analogy.** ORT GenAI is a **microwave meal factory**. A central kitchen (the model
builder) cooks each dish ahead of time for one specific oven (EP) and one portion size
(precision), and seals it in a tray (the ONNX folder). At home the microwave (the runtime) just
heats tray after tray, very reliably, on almost any oven. But you cannot change the recipe at
home, a tray for one oven does not fit another, and until recently every tray came in the
largest portion size whether you were hungry or not (KV reserved to `max_length`).

## 2. Facts
| Item | Value | Source (checked 2026-11-26) |
|---|---|---|
| Maker | Microsoft (builder files also carry "Modifications Copyright (C) 2026 Advanced Micro Devices") | wheel `models/builder.py` header, own reading |
| Licence | MIT | [PyPI](https://pypi.org/project/onnxruntime-genai/) |
| Languages | C++ runtime with C API; Python model builder; bundles Rust `llguidance` (structured output); bindings Python, C#, C, C++, Java | [docs](https://onnxruntime.ai/docs/genai/); Rust paths in `.so` strings (own reading) |
| Latest version | **0.20.0, 14 Nov 2026** (also `-cuda` and `-winml` 0.20.0 the same day) | [PyPI JSON](https://pypi.org/pypi/onnxruntime-genai/json) |
| Needs | `onnxruntime>=1.32.0` (CPU) or `onnxruntime-gpu>=1.32.0` (CUDA 13 libs) | PyPI `requires_dist` |
| Release rhythm | 0.15.0 (30 Jul) → 0.16.0 (13 Sep) → 0.17.0 (25 Sep) → 0.18.0 (14 Oct) → 0.19.0 (3 Nov) → 0.20.0 (14 Nov 2026): every 2-6 weeks | PyPI upload times |
| API status | `generate()` API "in preview and is subject to change" | [Python API docs](https://onnxruntime.ai/docs/genai/api/python.html) |
| Activity | Stars, commits, contributors: **unverified** (GitHub unreachable today) | — |
| DirectML package | `onnxruntime-genai-directml` stops at 0.14.1 (2 Jun 2026); builder still accepts `-e dml` | PyPI |
| Engine history | `OgaCreateEngine` and `dynamic_batching` strings already in 0.14.1 (2 Jun 2026); prefix-cache strings first seen in 0.17.0 (own reading of wheels; earlier versions not checked) | PyPI wheels |
| Main use | On-device and Windows LLMs (Phi, Qwen, Llama, Gemma) on CPU, NVIDIA, WebGPU, NPUs via WinML; increasingly small-batch GPU serving through the Engine | docs + builder choices; "increasingly serving" is my inference |

## 3. Architecture

```
 OFFLINE (Python, once per model x EP x precision)
 ┌───────────────────────────────────────────────────────────────────┐
 │ HF folder / HF id / fp16 GGUF / oci:// ModelPack                   │
 │        │  python -m onnxruntime_genai.models.builder -p int4 -e cpu│
 │        ▼                                                          │
 │ builder.py: pick class by config.architectures[0]                 │
 │ builders/base.py: emit ONNX nodes (GQA | PagedAttention | MHA,    │
 │   MatMulNBits, QMoE, RotaryEmbedding, SkipSimplifiedLayerNorm)     │
 │        ▼                                                          │
 │ out/: model.onnx + model.onnx.data + genai_config.json +          │
 │       tokenizer.json, tokenizer_config.json, chat template         │
 └───────────────────────────────────────────────────────────────────┘
 RUNTIME (C++ libonnxruntime-genai, C API "Oga*")
 ┌───────────────────────────────────────────────────────────────────┐
 │ Config ──► Model (ORT InferenceSession(s), EP chosen in config)    │
 │   │            ▲                                                  │
 │ Tokenizer      │ one Run() per step: input_ids, positions,        │
 │ (+ chat tmpl)  │ KV in/out (or block_table + seq lens), logits     │
 │   │            │                                                  │
 │   ├──► Generator (one batch, fixed at creation)                    │
 │   │      search: greedy / beam / top-k / top-p, penalties,         │
 │   │      llguidance mask, KV state, rewind_to(), MTP/drafters      │
 │   │                                                                │
 │   └──► Engine (many requests, added and removed over time)         │
 │          Scheduler: Static | FixedSlot | DynamicBatch              │
 │          CacheManager: fixed slots | paged blocks + prefix cache   │
 │          Executor ─► same ORT session ─► EventBuffer (token,       │
 │          finish reason, usage, errors)                             │
 └───────────────────────────────────────────────────────────────────┘
            ORT core ─► EP kernels (CPU MLAS/KleidiAI, CUDA plugin, WebGPU, ...)
```

**Request lifecycle, classic `Generator` path** (from the documented API):
1. `og.Model(folder)` reads `genai_config.json`, creates the ORT session on the EP named in
   `session_options.provider_options` (overridable with `Config.append_provider`).
2. `GeneratorParams.set_search_options(max_length=..., temperature=..., ...)`.
3. `Generator(model, params)` allocates state. With `past_present_share_buffer=true` the KV
   buffers are allocated once at `batch × kv_heads × max_length × head_size` per layer
   ([doc](https://onnxruntime.ai/docs/genai/howto/past-present-share-buffer.html)).
4. `append_tokens(prompt_ids)` runs the prompt (prefill) as one graph run.
5. Loop: `generate_next_token()` → one graph run with one new token per sequence → logits
   processing → sampling; `get_next_tokens()`; `TokenizerStream.decode()` for text.
6. `is_done()` on EOS or `max_length`. `rewind_to(n)` cuts the KV back for multi-turn chat.

**Request lifecycle, `Engine` path** (own reading of exported symbols, flow inferred):
1. `OgaCreateEngine(model)`; `OgaEngineGetCapabilities` reports configured max batch size, max
   request length and max scheduled tokens.
2. `OgaEngineCreateRequest(engine, RequestOptions)` → `Request`;
   `OgaRequestBeginTurn(request, tokens, TurnOptions)` with per-turn sampling, stop strings,
   seed, max/min tokens and guidance.
3. The app calls `OgaEngineRun(engine, EventBuffer)` repeatedly. Each call runs one scheduler
   step: the scheduler picks work under the token budget, the cache manager reserves blocks,
   one graph run happens, and events come back (`GetToken`, `GetFinishReason`,
   `GetMatchedStopStringIndex`, `GetUsage` with prompt, cached-prompt and generated tokens).
4. `OgaRequestCancelTurn`, `OgaRequestRewindToStartOfTurn`, `OgaRequestClose` end or undo work.
   `OgaEngineHasPendingRequests` tells the caller when the loop can stop.

There is **no HTTP server** in the library (no route or server strings found in the `.so`; own
reading). Serving products wrap it.

## 4. Key techniques and how ORT GenAI implements them

Pointers are into the 0.20.0 wheel at @68745ef (`onnxruntime_genai/models/...`). In the repo
this folder lives under `src/python/py/models/` (path unverified). C++ pointers name the class
seen in the binary's type info.

### 4.1 The model builder: ahead-of-time graphs, one per EP and precision
- **Dispatch by architecture string.** `builder.py` L748-892 is one long `if/elif` on
  `config.architectures[0]`: Bailing, ChatGLM, Ernie 4.5, Gemma 1-4, gpt-oss, Granite (+MoE
  hybrid), HunYuan, InternLM2, LFM2/LFM3, Llama, Mistral (+Mistral3 VL), Nemotron, OLMo, Phi
  1-4 (+MoE, vision, multimodal), Qwen2/2.5-VL/3/3-VL/3.5/3.5-MoE, SmolLM3, Whisper, and more.
  Same idea as ULIE's registry (ADR-0009), but the "layer builder" emits graph nodes, not code.
- **One base class does most of the work.** `builders/base.py` is 7,612 lines. Subclasses only
  flip flags. Example: `Qwen3Model.make_attention_init` (`builders/qwen.py` L37-44) just sets
  `q_norm = k_norm = True` and calls the parent.
- **Attention op chosen per (EP, dtype).** `make_attention_init` (base.py L836-863): paged if
  asked → else `GroupQueryAttention` if `is_gqa_supported()` (L754-765: CPU fp32, CUDA
  fp16/bf16, DML fp16, WebGPU fp16/fp32, TRT-RTX fp16/bf16) → else packed `Attention` → else
  `MultiHeadAttention`. Shared past/present buffers are turned on only for GQA and paged
  (L863).
- **Valid combinations** printed by the CLI (builder.py ~L1352): FP32 CPU, FP32/FP16/BF16 CUDA,
  FP16 DML, FP16/BF16 TRT-RTX, INT8 CPU/CUDA/WebGPU, INT4 CPU/CUDA/DML/WebGPU.
- **Inputs.** HF folder or id, **fp16/fp32 GGUF** (not k-quants), or an `oci://` ModelPack
  artefact (builder.py L954-973). Pre-quantised AWQ, GPTQ, Quark, ModelOpt and Olive checkpoints
  have loaders in `models/loaders/`.

### 4.2 Weight quantisation: `MatMulNBits`
- `--precision int4|int8` replaces each `MatMul` with `MatMulNBits` (block-wise, default block
  32; choices 16-256). Algorithms: `default`/`rtn`, `k_quant`, plus "last matmul in int8" mixes
  (builder.py `--extra_options` help, L1008 onward).
- `accuracy_level` sets the compute type of the activations: **4 = int8, default on CPU**;
  0 elsewhere. So the CPU int4 path quantises activations to int8 and uses integer dot products
  (MLAS / KleidiAI kernels in ORT).
- On CPU, model I/O stays **fp32** (`is_gqa_supported` lists only `("cpu", FLOAT)`), so the CPU
  KV cache is fp32 too: double the memory of fp16.

### 4.3 KV cache, classic: graph inputs and outputs
- Shapes (base.py L232-274): past `[batch, kv_heads, past_sequence_length, kv_cache_dim]`,
  present `[batch, kv_heads, total_sequence_length, kv_cache_dim]`. The last dim is symbolic so
  the same export serves plain and quantised KV.
- `past_present_share_buffer=true`: past and present "point to the same memory block", sized
  to `max_length`. `false`: present is "re-allocated before every forward pass" and copied
  ([doc](https://onnxruntime.ai/docs/genai/howto/past-present-share-buffer.html)). Beam search
  needs `false`.
- **Worked cost for ULIE's first model** (Qwen3-0.6B: 28 layers, 8 KV heads, head 128; values
  from its HF `config.json` as I recall it, unverified today): per token K+V = 2 × 28 × 8 × 128 =
  57,344 values. At `max_length` 4,096 that is 235 M values per sequence = **448 MiB fp16** or
  **896 MiB fp32 (CPU)**, reserved even for a 20-token chat.
- Doc slip: the doc's example "1 × 8 × 4096 × 128 = 4GB" is a count of values for one layer's K,
  not bytes for the cache. Read the formula, not the number.
- Sliding window: `window_size`, `slide_key_value_cache` options; a `windowed_kv_cache` export
  option exists, but "Graph capture is not supported with window-sized KV caches" (`.so` string).

### 4.4 Paged KV and the Engine (new, CUDA/WebGPU only)
- **Turned on at export.** `--extra_options use_paged_attention=true`. `make_paged_attention_init`
  (base.py L803-822) refuses anything except CUDA fp16/bf16 or WebGPU fp16. **Default block
  size 256** (`paged_block_size`), much larger than vLLM's 16-64. Blocks must divide
  `original_max_position_embeddings` for LongRoPE models.
- **Cache layout** `[num_blocks, block_size, kv_heads, head_size]` (L635-636, L691-692). The graph
  takes `block_table`, `cumulative_sequence_lengths`, `past_sequence_lengths`, optional
  `logits_indices` (L1345-1354). No attention mask: a flat, varlen token batch, like vLLM.
- **Engine config written by the builder** (`make_paged_engine_config`, L1380-1396):

  | `engine.dynamic_batching` key | Default | Meaning |
  |---|---|---|
  | `block_size` | 256 | tokens per KV block |
  | `max_batch_size` | 100 | max running requests |
  | `num_blocks` *or* `gpu_utilization_factor` | factor 0.6 | fixed pool size, or share of free GPU memory; the two are **mutually exclusive** (builder.py L178-185) |
  | `max_scheduled_tokens` | unset | per-step token budget (vLLM's `max_num_batched_tokens`) |
  | `prefix_caching` | on, forced off for sliding-window layers | reuse KV of shared prompt prefixes |
  | `search.chunk_size` | unset (forced for ring-buffer window layers) | chunked prefill cap per request |

- **WebGPU** cannot query free memory, so `num_blocks` is required there (builder check and
  `.so` string).
- **Schedulers** (C++ type info): `Generators::StaticBatchScheduler`, `FixedSlotScheduler`,
  `DynamicBatchScheduler`, plus `FixedSlotCacheManager` and a paged cache manager. Error
  strings show the rules: "search.chunk_size requires dynamic batching; the static batch
  scheduler cannot chunk a prefill"; "num_blocks is too small to allocate at least 1 target block
  per batch slot"; "Dynamic scheduler planning failed and the Engine is no longer healthy"
  (fail-fast, like ULIE's D17).
- **Prefix cache** has an LRU-like "reclaimable order", null-block checks, a hash for hybrid
  models, and optional **on-disk snapshots** (`engine.dynamic_batching.snapshot_cache.directory`).
- **Preemption:** no string about preemption, swap or recompute was found. How the dynamic
  scheduler behaves when blocks run out is **unverified**.
- **Kernels:** CUDA `PagedAttention` got a split-KV paged decode kernel and quantised KV in ORT
  PR [#29912](https://github.com/microsoft/onnxruntime/pull/29912) ("XQA-based" decode,
  measured through genai on gpt-oss-20b / H200; from the earlier note, page not reachable today).
  WebGPU first gathered pages into padded scratch, then gained a direct paged path
  ([commit 62aced3](https://app.semanticdiff.com/gh/microsoft/onnxruntime/commit/62aced3b0f19c8bae3e61abbe5fb60618d9d2e82)).
- **KV quantisation and rotation:** per-token KV quant and Hadamard KV rotation both "require
  CUDA PagedAttention" (base.py L865-888).

### 4.5 Search, sampling, structured output
- Greedy, beam, top-k, top-p, temperature, repetition penalty, no-repeat n-gram, min/max length
  ([docs](https://onnxruntime.ai/docs/genai/)). The Engine moves these to per-turn options
  (`OgaTurnOptionsSet*`).
- **Structured output** uses Microsoft's `llguidance` (Rust), statically linked: its Lark/JSON
  schema parser strings are in the `.so`. Evidence that a Rust library inside a C++ binary
  ships fine on Windows, Linux and macOS (relevant to ADR-0006 and the `GrammarBackend` plan).

### 4.6 Speculative decoding and graph capture
- Builder modules `mtp.py`, `dflash2.py`, `block_drafter.py`, `dspark.py` export drafters and
  multi-token-prediction heads; the C API has `OgaCreateMtpGenerator` and
  `OgaRequestSetDraftTokens`. "An Engine-hosted MTP head requires dynamic batching" and "CUDA
  graph capture must be enabled for speculative decoding" (`.so` strings).
- CUDA graphs: `enable_cuda_graph` export option; buffers sized by max batch; "Block table
  exceeds the capacity reserved for graph capture". Same bucketing problem ULIE will meet.

## 5. Support matrix
| Dimension | Supported (0.20.0) | Notes |
|---|---|---|
| Builder EPs | `cpu`, `cuda`, `dml`, `webgpu`, `NvTensorRtRtx` | builder.py L991-997 |
| Runtime EPs | Whatever ORT 1.32 offers (CPU, CUDA plugin, TensorRT, WebGPU, OpenVINO, QNN, DirectML, ...) | earlier note; a model is still built for one EP |
| Python wheels | Linux x86-64/arm64, Windows x64/arm64, macOS arm64 (CPU); CUDA: Linux x86-64/arm64, Windows x64; WinML: Windows | PyPI file lists |
| Python | 3.11-3.14 | PyPI |
| CUDA | 13 (through `onnxruntime-gpu` 1.32); last CUDA 12 pair is `-cuda` 0.14.x + `onnxruntime-gpu` 1.26 | PyPI `requires_dist` |
| AMD GPU | No `rocm`/`migraphx` choice in the builder; AMD contributes code (copyright line) | own reading |
| Precisions | fp32, fp16, bf16, int8, int4 weights; int2/mixed QMoE on CUDA; NVFP4/MXFP4 for MoE | builder help text |
| Paged KV + dynamic batching | CUDA fp16/bf16, WebGPU fp16 | base.py L803-813 |
| Model families | ~40 architecture strings (text, vision, audio, MoE, hybrid linear attention) | builder.py L748-892 |
| Inputs | HF safetensors, fp16/fp32 GGUF, oci ModelPack, pre-quantised AWQ/GPTQ/Quark/ModelOpt | builder.py, `loaders/` |
| T4 (sm75) | GQA fp16 path: expected to work. Paged path on sm75: **unverified** | — |

## 6. API and deployment
**Python, classic loop** (documented methods; my sketch, run it in §10):
```python
import onnxruntime_genai as og
model = og.Model("qwen3-0.6b-int4-cpu")
tok = og.Tokenizer(model); stream = tok.create_stream()
params = og.GeneratorParams(model)
params.set_search_options(max_length=512, temperature=0.0)
gen = og.Generator(model, params)
gen.append_tokens(tok.encode("Why is the sky blue?"))
while not gen.is_done():
    gen.generate_next_token()
    print(stream.decode(gen.get_next_tokens()[0]), end="", flush=True)
```
**Engine** (Python classes `Engine`, `Request`, `RequestOptions`, `TurnOptions`,
`EngineEventBuffer`, `EngineEvent`, `EngineCapabilities` exist in the 0.20 binding; method
names seen include `create_request`, `begin_turn`, `cancel_turn`, `close`,
`has_pending_requests`). **Exact signatures are undocumented today**: use `help(og.Engine)`.

**Deployment facts:**
- Install one EP package per environment: `onnxruntime-genai`, `-cuda` or `-winml`
  ([install](https://onnxruntime.ai/docs/genai/howto/install.html)). Since 0.4 the ORT core is a
  separate package.
- Output folder = the deployable unit: ONNX + external data + `genai_config.json` + tokenizer.
- No server, no metrics endpoint, no auth: an app or product supplies those.
- **Telemetry:** the `.so` contains Microsoft's 1DS events SDK (`Microsoft::Applications::Events`)
  and the API has `OgaSetTelemetryEnabled`. Default state and what is sent: **unverified**.
  ULIE should state plainly that it sends nothing (ADR-0020).

## 7. Performance and weaknesses

### Published numbers (all vendor claims; no independent serving benchmark found)
| Claim | Conditions | Source |
|---|---|---|
| ORT GenAI 137.59 tok/s vs llama.cpp 109.47 tok/s (1.26×); 1.59× at prompt 2,048 | Phi-3 Mini ONNX, 1× A100 80 GB, batch 1, prompt 16 | Microsoft ISE blog, May 2025 ([link](https://devblogs.microsoft.com/ise/running-rag-onnxruntime-genai); page 404 today, numbers via search snippet and the earlier note) |
| Phi-2 int4: avg 3.9×, up to 13.42× vs llama.cpp; fp16 token generation up to 1.64× | 1× A100, batch 1 best case; versions not given | [ORT blog, 26 Feb 2024](https://onnxruntime.ai/blogs/accelerating-phi-2) |
| Llama-3.2-1B-Instruct int4: 54.66 tok/s decode, TTFT 452 ms, peak 1,248 MB | AWS Graviton G4, ORT 1.26 CPU + KleidiAI, batch 1, prompt 128, gen 60 | [Arm model page](https://developer.arm.com/ai/models/hugging-face/Arm/llama-3-2-1b-instruct-onnx-genai-int4-kquantlast-emb-int8-graviton-g4/llama-3.2-1b-instruct-int4-onnx) |
| Paged decode speed-ups on gpt-oss-20b | 1× H200, via genai Engine | ORT PR #29912 (earlier note; not re-read today) |

Read these with care. They are single-stream (batch 1) except the PR, run by the makers, often on
old versions, and the llama.cpp builds and settings are not given.

### Weaknesses (against ULIE's goals)
- **Export lock-in.** A model built for CUDA fp16 does not run on CPU int4. Every new
  architecture needs builder code and often a new contrib op per EP.
- **Static KV by default.** Non-paged models reserve `max_length` per sequence (§4.3).
- **Paged/Engine path is narrow and young.** CUDA/WebGPU only, block 256 fixed at export,
  undocumented, preemption behaviour unknown.
- **Docs lag code.** The config reference does not list `engine`, `chunk_size` or the Engine API
  ([config docs](https://onnxruntime.ai/docs/genai/reference/config.html)); the install page still
  says CUDA 12 while the wheels need CUDA 13.
- **No serving layer.** No HTTP, admission control, metrics or auth.
- **EP churn.** DirectML genai packages stopped at 0.14.1; ROCm EP removed from ORT (earlier note).

## 8. Strengths, weaknesses, when to choose it
| Strengths | Weaknesses |
|---|---|
| Runs nearly everywhere ORT runs: Windows, ARM, Mac, browsers (WebGPU), NPUs | One export per EP × precision; no GGUF k-quants |
| Strong CPU int4 path (MatMulNBits + int8 activations, KleidiAI on ARM) | KV inside the graph; paged only on CUDA/WebGPU |
| Stable C API, many language bindings, small install | API still "preview"; docs behind code |
| Fast new-model support (~40 architectures) and MoE/hybrid ops | Serving features new, unbenchmarked independently |
| Built-in structured output (llguidance), LoRA, speculative heads | Telemetry SDK inside; behaviour unverified |

**Choose it when** you ship an LLM inside a desktop, mobile or Windows app, need one API from
CPU to NPU, and serve one or a few users. **Don't choose it** for multi-tenant GPU serving
today (vLLM/SGLang), for GGUF-native local use (llama.cpp), or when you need AMD GPUs.

## 9. What ULIE should take
| Idea from ORT GenAI | Verdict | How, for ULIE | ADR |
|---|---|---|---|
| ORT GenAI as a CPU + T4 baseline | **Reuse** (tool only) | Add to the benchmark set next to llama.cpp for single-stream CPU numbers; not a runtime dependency | [0021](../../../adr/0021-testing-and-benchmarking-approach.md) |
| KV as graph inputs/outputs sized to `max_length` | **Do differently** | Confirms ADR-0016: runtime-owned paged pool; backends get a block-table view | [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md), [0005](../../../adr/0005-backend-abstraction.md) |
| Flat varlen batch: `block_table` + `cumulative_sequence_lengths` + `past_sequence_lengths` + `logits_indices` | **Copy idea** | Same shape as our CSR page table; add `logits_indices` so only the last token of each prompt chunk computes logits | [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| Block size 256 by default | **Do differently** | Keep 16 and measure 16/32/64; 256 wastes up to 255 slots per sequence on short chats | [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| `num_blocks` xor `gpu_utilization_factor`, refused if both set | **Copy idea** | Same in our YAML: two sizing policies, mutually exclusive, error if both | [0013](../../../adr/0013-configuration-flags-env-yaml.md) |
| `max_scheduled_tokens` budget + per-request `chunk_size` | **Copy idea** (already planned) | Matches the token-budget scheduler; the per-request cap stops one long prompt from taking the whole step | [0017](../../../adr/0017-token-budget-step-scheduler.md) |
| Three schedulers behind one interface (static, fixed-slot, dynamic) | **Copy idea (light)** | Our `Policy` interface; a "fixed-slot" mode is a cheap CPU default (matches no-evict admission) | [0017](../../../adr/0017-token-budget-step-scheduler.md) |
| Event buffer: token, finish reason, matched stop index, usage incl. cached prompt tokens | **Copy idea** | Shape of our engine request API's stream events; `cached_tokens` feeds the OpenAI `usage` field and metrics | [0011](../../../adr/0011-openai-compatible-http-api.md), [0019](../../../adr/0019-observability-metrics-and-profiling-markers.md) |
| "Engine is no longer healthy" after a planning failure | **Copy idea** | Same as D17 fail-fast; expose it on `/ready` | [0012](../../../adr/0012-staged-process-model.md) |
| Hand-fused export-time ops per (EP, dtype) | **Do differently** | ULIE writes model code calling ops from the registry at load time; no export step | [0009](../../../adr/0009-model-architecture-registry-and-scope.md), [0005](../../../adr/0005-backend-abstraction.md) |
| CPU int4 with int8 activations (accuracy level 4) | **Copy idea, later** | Same trick for our GGUF Q4 CPU GEMV (int8 dot products) | [0004](../../../adr/0004-kernel-strategy-split-hybrid.md) |
| ONNX as a model format | **Do differently** | Stays out (ADR-0010); safetensors + GGUF only | [0010](../../../adr/0010-model-formats-safetensors-then-gguf.md) |
| llguidance linked into a C++ library | **Copy idea** | Evidence that a Rust dependency ships cross-platform; supports the tokenizer shim and llguidance as second grammar backend | [0006](../../../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md), [0018](../../../adr/0018-build-and-dependencies.md) |
| Built-in telemetry SDK | **Do differently** | No phone-home; say so in the security doc | [0020](../../../adr/0020-security-model.md) |

## 10. Hands-on study plan
Follow the [benchmark protocol](../../../design-history/benchmarking.md). Note versions, threads and lengths
for every number.

**Exercise 1: CPU, build and run (local 6-core AVX2, ~14 GB RAM).** About 1 hour.
```bash
python3 -m venv ~/venvs/ortg && . ~/venvs/ortg/bin/activate
pip install "onnxruntime-genai==0.20.0" "onnxruntime==1.32.0" onnx-ir transformers tqdm
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m onnxruntime_genai.models.builder -m Qwen/Qwen3-0.6B \
  -o ~/ortg/qwen3-0.6b-int4-cpu -p int4 -e cpu -c ~/ortg/cache
ls -lh ~/ortg/qwen3-0.6b-int4-cpu && python -m json.tool ~/ortg/qwen3-0.6b-int4-cpu/genai_config.json | head -60
```
Record: build time, peak RAM (`/usr/bin/time -v` in front of the builder), folder size.
If the builder asks for packages (for example `onnxruntime` quantisation extras), install them
and write the list down.

**Exercise 2: look inside the graph.**
```bash
pip install onnx
python - <<'EOF'
import onnx, collections
m = onnx.load("/home/sandy/ortg/qwen3-0.6b-int4-cpu/model.onnx", load_external_data=False)
print(collections.Counter(n.op_type for n in m.graph.node).most_common(15))
print([i.name for i in m.graph.input][:8])
EOF
```
Expect `MatMulNBits`, `GroupQueryAttention`, `SkipSimplifiedLayerNormalization`. Map each to the
ULIE op that will replace it.

**Exercise 3: timing and the static KV cost.** Save as `~/ortg/bench.py`:
```python
import sys, time, onnxruntime_genai as og
model = og.Model(sys.argv[1]); tok = og.Tokenizer(model)
prompt = tok.encode("Explain paged attention in three sentences. " * int(sys.argv[3]))
p = og.GeneratorParams(model); p.set_search_options(max_length=int(sys.argv[2]), do_sample=False)
g = og.Generator(model, p); t0 = time.perf_counter()
g.append_tokens(prompt); g.generate_next_token(); t1 = time.perf_counter(); n = 1
while not g.is_done() and n < 128: g.generate_next_token(); n += 1
t2 = time.perf_counter()
print(f"prompt={len(prompt)} TTFT={1000*(t1-t0):.0f}ms decode={(n-1)/(t2-t1):.1f} tok/s")
```
```bash
for L in 1024 4096 16384; do /usr/bin/time -f "maxRSS=%MKB" python ~/ortg/bench.py ~/ortg/qwen3-0.6b-int4-cpu $L 4; done
for R in 1 16 64; do python ~/ortg/bench.py ~/ortg/qwen3-0.6b-int4-cpu 4096 $R; done
```
Check: does max RSS grow with `max_length` even for the same short prompt (§4.3 predicts about
224 KiB per token in fp32 across all layers, so about 224 MiB per 1,024 tokens of `max_length`)? Run the same model in
llama.cpp (Q4_K_M GGUF, same threads) for comparison.

**Exercise 4: Kaggle T4 (GPU, free).**
```bash
nvidia-smi --query-gpu=name,driver_version --format=csv   # need driver >= 580 for CUDA 13
# driver >= 580:
pip install "onnxruntime-genai-cuda==0.20.0" "onnxruntime-gpu==1.32.0"
# driver < 580 (CUDA 12 fallback; 0.14.1 already exports the Engine API, but no prefix cache):
# pip install "onnxruntime-genai-cuda==0.14.1" "onnxruntime-gpu==1.26.0"
python -m onnxruntime_genai.models.builder -m Qwen/Qwen3-0.6B -o /kaggle/working/q3-fp16-cuda -p fp16 -e cuda
python bench.py /kaggle/working/q3-fp16-cuda 4096 16
```
Then try the paged export and record whether it works on sm75:
```bash
python -m onnxruntime_genai.models.builder -m Qwen/Qwen3-0.6B -o /kaggle/working/q3-paged \
  -p fp16 -e cuda --extra_options use_paged_attention=true paged_block_size=16 num_blocks=2048
python -c "import onnxruntime_genai as og; help(og.Engine); help(og.Request)" | head -80
```
If it runs, write a 30-line script that submits 1, 4 and 16 requests through `Engine` and
measures total tok/s. If it fails, save the error: that answers the "paged on T4" question.

## 11. Quiz
1. What are the two halves of ORT GenAI, and which one decides the attention op?
2. Why does a non-paged ORT GenAI model use memory for `max_length` tokens even for a short chat?
3. Which (EP, dtype) pairs can use `PagedAttention` in 0.20, and what is the default block size?
4. What do `num_blocks` and `gpu_utilization_factor` do, and why can't you set both?
5. On the CPU int4 path, what does `accuracy_level=4` change?
6. Name two ideas ULIE copies from the Engine and one thing it deliberately does differently.

<details><summary>Answers</summary>

1. The offline Python model builder and the C++ runtime. The builder decides: it picks
   `PagedAttention`, `GroupQueryAttention`, packed `Attention` or `MultiHeadAttention` per
   (EP, dtype) when it writes the graph (`make_attention_init`).
2. KV is a graph input/output. With `past_present_share_buffer=true` one buffer of
   `batch × kv_heads × max_length × head_size` per layer is allocated when the generator is
   created, so the size depends on `max_length`, not on the prompt.
3. CUDA fp16, CUDA bf16 and WebGPU fp16. Default `paged_block_size` is 256.
4. Both size the paged KV pool: a fixed number of blocks, or a share (default 0.6) of free GPU
   memory. They are two different sizing policies, so the builder refuses both together.
   WebGPU must use `num_blocks` because it cannot report free memory.
5. Activations (input A of `MatMulNBits`) are quantised to int8, so the int4 weights are
   multiplied with integer dot products; it is the CPU default.
6. Copy: mutually exclusive pool-sizing keys; `max_scheduled_tokens` + per-request chunk cap;
   an event stream with usage and cached-prompt tokens; fail-fast "not healthy" state;
   `logits_indices`. Do differently: KV owned by the runtime (not the graph), small block size
   (16, measured), no export step, no telemetry.
</details>

## 12. Sources
All checked 2026-11-26 unless noted.
- Wheel `onnxruntime_genai-0.20.0-cp314-cp314-manylinux_2_28_x86_64.whl`, commit 68745ef (own
  reading of `models/builder.py`, `models/builders/base.py`, `models/builders/qwen.py`, and
  `nm -D` / `strings` of `libonnxruntime-genai.so` and the Python extension):
  https://pypi.org/project/onnxruntime-genai/0.20.0/
- PyPI JSON (versions, dates, dependencies): https://pypi.org/pypi/onnxruntime-genai/json,
  https://pypi.org/pypi/onnxruntime-genai-cuda/json, https://pypi.org/pypi/onnxruntime-genai-directml/json,
  https://pypi.org/pypi/onnxruntime-gpu/json
- Docs overview: https://onnxruntime.ai/docs/genai/
- Python API: https://onnxruntime.ai/docs/genai/api/python.html
- Config reference: https://onnxruntime.ai/docs/genai/reference/config.html
- Past/present buffer sharing: https://onnxruntime.ai/docs/genai/howto/past-present-share-buffer.html
- Install: https://onnxruntime.ai/docs/genai/howto/install.html
- Repo (unreachable today): https://github.com/microsoft/onnxruntime-genai
- ORT PR #29912, CUDA PagedAttention decode (via earlier note, 2026-11-24): https://github.com/microsoft/onnxruntime/pull/29912
- WebGPU PagedAttention commit 62aced3: https://app.semanticdiff.com/gh/microsoft/onnxruntime/commit/62aced3b0f19c8bae3e61abbe5fb60618d9d2e82
- ORT blog, Phi-2 and friends (vendor claim): https://onnxruntime.ai/blogs/accelerating-phi-2
- Microsoft ISE blog (vendor claim; 404 today): https://devblogs.microsoft.com/ise/running-rag-onnxruntime-genai
- Arm model page, Graviton G4 (vendor claim): https://developer.arm.com/ai/models/hugging-face/Arm/llama-3-2-1b-instruct-onnx-genai-int4-kquantlast-emb-int8-graviton-g4/llama-3.2-1b-instruct-int4-onnx
- Earlier ULIE teardown: [../../engines/onnx-runtime.md](../../engines/onnx-runtime.md)
- Related ULIE notes: [paged-attention](../techniques/paged-attention.md),
  [continuous-batching](../techniques/continuous-batching.md),
  [prefix-caching](../techniques/prefix-caching.md),
  [structured-decoding](../techniques/structured-decoding.md), [llama-cpp](llama-cpp.md), [vllm](vllm.md)
