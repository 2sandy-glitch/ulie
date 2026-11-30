# Engine deep dive: LM Studio

**Status:** researched 2026-11-26 (draft, awaiting owner review) · **Sibling notes:**
[llama-cpp.md](llama-cpp.md) (the engine LM Studio wraps for GGUF), [vllm.md](vllm.md).
LM Studio is **partly closed source**. The desktop app, the `llmster` daemon and the llama.cpp
wrapper ("llm-engine") are proprietary. The open parts were read from shallow clones on
2026-11-26:

| Repo (MIT) | Commit | Date | Called below |
|---|---|---|---|
| [lmstudio-ai/mlx-engine](https://github.com/lmstudio-ai/mlx-engine) | `8142de9` | 2026-11-24 | @mlx |
| [lmstudio-ai/lms](https://github.com/lmstudio-ai/lms) (CLI) | `138dcff` | 2026-11-09 | @lms |
| [lmstudio-ai/lmstudio-js](https://github.com/lmstudio-ai/lmstudio-js) (TS SDK) | `8142147` | 2026-11-24 | @js |
| [lmstudio-ai/lmstudio-python](https://github.com/lmstudio-ai/lmstudio-python) | `1679683` | 2025-10-27 | @py |

"Own reading" means I read the code myself and nobody else has confirmed it. Anything about the
closed parts comes from LM Studio's docs, blog and changelog: these are **vendor claims**.

## 1. Plain-English summary
- **What it is.** A desktop app (macOS, Windows, Linux) for finding, downloading, chatting with
  and serving LLMs on your own machine. It is free to use but not open source.
- **It is not one engine; it is a host for engines.** GGUF models run on LM Studio's wrapper around
  **llama.cpp**. MLX models on Apple Silicon run on its open **mlx-engine** (Python, built on
  Apple's `mlx-lm`). Newer Apple-only engines ("Splash", internal name "yuzu") also appear.
- **Engines are separate downloads ("runtimes").** They update without a new app release. You can
  pick the engine and version per model (0.4.29).
- **Since 0.4.0 (Jan 2026) it is also a server.** `llmster` is the same core without the GUI, for
  Linux boxes and cloud VMs. It speaks OpenAI-compatible, Anthropic-compatible and its own REST API
  on port 1234, plus a WebSocket API for its SDKs.
- **Parallel requests use llama.cpp's continuous batching** (default 4 at a time, unified KV). MLX
  got continuous batching later (mlx-engine 1.0.0 for text, 1.8.5 for vision).
- **It is a product layer, not a serving system.** Its value is model discovery, memory estimates
  ("will this fit?"), chat templates, tool-call parsing and a good UI. Raw speed is mostly the
  speed of the engine underneath.
- **For ULIE:** copy its ideas for user experience (fit estimate, idle unload, JIT load, engine
  version pinning). Do not copy its engine internals: they are llama.cpp's and mlx-lm's.

**Everyday analogy.** LM Studio is a **music player app**. It does not make the sound itself: the
audio chip (llama.cpp, MLX) does. The app finds songs (models), checks your speaker can play them
(memory fit), lets you pick a decoder per file (runtime per model) and plays to other devices (the
server, LM Link). ULIE is building the audio chip, so it learns from the app's buttons, not its
sound.

## 2. Facts
| Item | Value | Source |
|---|---|---|
| Maker | Element Labs, Inc. (brand "LM Studio") | Copyright line in @js `LICENSE`; [app terms](https://lmstudio.ai/app-terms) (checked 2026-11-26) |
| Licence | **App and llmster: proprietary.** Terms (23 Aug 2026) allow "personal and / or internal business purposes"; reverse engineering, redistribution and hosting as a service are forbidden. **mlx-engine, lms CLI, lmstudio-js, lmstudio-python: MIT** | [app terms](https://lmstudio.ai/app-terms), repo `LICENSE` files (checked 2026-11-26) |
| Languages | Closed core: not public (the app is an Electron-style desktop app: **unverified**). Open: TypeScript (lms, SDK), Python 3.11 (mlx-engine, Python SDK). Engines: llama.cpp (C/C++), MLX (C++/Metal + Python) | repos; [MLX blog](https://lmstudio.ai/mlx) (checked 2026-11-26) |
| Latest version | **0.4.29** (build 2), 25 Nov 2026: per-model engine/version overrides, Splash for GGUF and MLX on Mac. llama.cpp runtime **2.50.0 = upstream b11337** shipped in 0.4.26 (13 Oct 2026). SDK `@lmstudio/sdk` 2.1.0; `lms` 0.4.1; Python SDK 1.6.0b1 | [changelog](https://lmstudio.ai/changelog/lmstudio), [0.4.26](https://lmstudio.ai/changelog/lmstudio-v0.4.26), [0.4.29](https://lmstudio.ai/changelog/lmstudio-v0.4.29) (checked 2026-11-26); `package.json`/`pyproject.toml` in clones |
| Activity | App: about one minor release a month in 2026 (0.4.0 Jan → 0.4.29 Nov). mlx-engine and SDK commits two days ago. GitHub star counts **not checked** (API rate-limited) | changelog; clone dates |
| Main use | Running and trying models on a personal computer; local OpenAI-compatible endpoint for apps and coding agents; since 0.4 also headless serving for small teams | [0.4.0 blog](https://lmstudio.ai/blog/0.4.0) (checked 2026-11-26) |
| Platforms | macOS 14+ on Apple Silicon only; Windows x64 (AVX2 needed) and ARM; Linux x64 and arm64 (AppImage, Ubuntu 20.04+, newer than 22 "not well tested") | [system requirements](https://lmstudio.ai/docs/app/system-requirements) (checked 2026-11-26) |

## 3. Architecture

```
  GUI (chat, model search, load settings)      lms CLI (MIT)      your app
        │ in-process                           │ WebSocket        │ HTTP (OpenAI / Anthropic / REST v1)
        │                                      │ (@lmstudio/sdk)  │ SDK: WebSocket ws://127.0.0.1:1234
 ┌──────▼──────────────────────────────────────▼──────────────────▼────────────┐
 │ LM Studio core = "llmster" when headless            (CLOSED SOURCE)          │
 │  HTTP server :1234  /v1/chat/completions /v1/responses /v1/messages          │
 │                     /v1/embeddings /v1/completions /api/v1/chat …            │
 │  model registry + downloader (HF, lmstudio-community, LM Link remote models)  │
 │  resource estimator ("--estimate-only", autoFit) · JIT load · idle TTL evict │
 │  chat template (Jinja) · tool-call + reasoning parsing · structured output    │
 │  MCP client · plugins · per-model load config (lms-kv-config schema)         │
 ├──────────────────────────────┬───────────────────────────┬──────────────────┤
 │ "llm-engine" (CLOSED)        │ mlx-engine (MIT, Python)  │ Splash/"yuzu"    │
 │ wraps llama.cpp b11337       │ mlx-lm + mlx-vlm +        │ (CLOSED, Apple   │
 │ runtime 2.50.0               │ Outlines; BatchGenerator  │ M3+, macOS 26.4+,│
 │ variants: CPU, CUDA 12/13,   │ thread; LRU prompt cache; │ Neural Engine    │
 │ Vulkan, ROCm, Metal          │ disk KV checkpoints       │ prefill)         │
 └──────────────────────────────┴───────────────────────────┴──────────────────┘
          each engine = a downloadable "runtime extension pack" (lms runtime get/select)
```

The SDK schema also has a `vllm` scope (`gpuMemoryUtilization`, `reasoningParser`,
`toolCallParser`) in @js `packages/lms-kv-config/src/schema.ts`. I found **no public announcement**
of a vLLM engine, so treat it as unreleased or internal (**unverified**).

**Life of one request (GGUF model, server on, JIT on).** Steps marked (doc) are from docs; the
inside of the closed core is not visible.
1. Client sends `POST /v1/chat/completions` with `model: "qwen3-0.6b"` to `:1234` (doc).
2. If auth is on, the core checks the `Authorization: Bearer` token (doc).
3. If the model is not loaded and JIT is on, the core loads it with saved per-model settings
   (context length, GPU offload, `numParallelSessions`, KV quant type) (doc).
4. The core renders the chat template (Jinja from the GGUF or an override) and attaches tool and
   JSON-schema constraints (doc; schema fields in @js `lms-kv-config`).
5. The request goes to the llama.cpp engine. It joins a free slot (default 4 parallel) in
   llama.cpp's continuous batching loop; the KV pool is unified, not split per slot (0.4.0 blog).
   If all slots are busy it waits in a queue (doc).
6. Tokens stream back. The core parses reasoning (`<think>`) and tool calls into structured fields
   and sends SSE chunks (doc).
7. After `ttl` seconds idle, a JIT-loaded model is unloaded (doc: idle TTL and auto-evict).

On MLX the same steps apply, but step 5 goes to mlx-engine's `BatchedModelKit` (section 4).

## 4. Key techniques and how LM Studio implements them

| Technique | How LM Studio does it | Where to look |
|---|---|---|
| Engine plug-in model | Each engine is a versioned "runtime extension pack" downloaded separately. `lms runtime ls/get/select/update/survey` manage them. 0.4.29 adds per-model engine + version override | @lms `src/subcommands/runtime/*.ts`; [0.4.29](https://lmstudio.ai/changelog/lmstudio-v0.4.29) |
| One config schema for all engines | Typed keys grouped by scope: `llm.load.contextLength`, `llm.load.llama.*` (flashAttention, kCacheQuantizationType, tryMmap, argumentsOverride), `llm.load.mlx.*` (diskCache, kvCacheQuantization), `llm.prediction.*` (sampling, tools, structured) | @js `packages/lms-kv-config/src/schema.ts` (own reading) |
| Continuous batching (GGUF) | Reuses llama.cpp server-style slots and unified KV inside the closed "llm-engine". Default `Max Concurrent Predictions` = 4 | [0.4.0 blog](https://lmstudio.ai/blog/0.4.0), [parallel requests doc](https://lmstudio.ai/docs/app/advanced/parallel-requests) |
| Continuous batching (MLX) | A background thread runs `mlx_lm.BatchGenerator` with `completion_batch_size = max_seq_nums` and `prefill_batch_size = 1`. A new prompt **pauses decode**, is prefilled, then joins the batch (a code comment says this may become configurable). Requests arrive via a `Queue` | @mlx `mlx_engine/model_kit/batched_model_kit.py` `_generate()` (own reading) |
| Prompt (prefix) cache, MLX | `CacheWrapper` keeps live KV + an `LRUPromptCache` history (10 entries) from mlx-lm; reuses the longest matching prefix and trims the rest | @mlx `mlx_engine/cache_wrapper.py` |
| Disk KV checkpoints | Checkpoints every 256 tokens to one LRU scratch file in `/tmp`, cleared on unload; helps agent "rewind" on hybrid (Qwen 3.5) and sliding-window (Gemma 4) models whose cache cannot be trimmed | [MLX agentic blog](https://lmstudio.ai/blog/mlx-engine-agentic-workloads) (5 Jun 2026); `llm.load.mlx.diskCache` |
| KV cache quantization | llama.cpp: separate K and V types. MLX: `kv_bits`, `kv_group_size`, `quantized_kv_start` (quantize after N tokens) | @js schema; @mlx `utils/kv_cache_quantization.py` |
| Speculative decoding | Draft model, MTP heads, DFlash/DSpark "assistant drafters" (0.4.22, needs llama.cpp runtime ≥ 2.29.1); flags `--speculative-draft-*` | @lms `src/subcommands/load.ts`, `loadSpeculativeDecoding.ts`; [changelog](https://lmstudio.ai/changelog/lmstudio) |
| Memory-fit estimate | `lms load --estimate-only` and `--auto` pick context and GPU placement from free memory; `autoFit` per engine | @lms `load.ts`; @js schema |
| Structured output | MLX: Outlines (JSON schema → token mask). GGUF: llama.cpp grammar (closed wrapper; GBNF path assumed, **unverified**) | @mlx `README.md`, `utils/outlines_transformer_tokenizer.py` |
| Vision | mlx-lm text model is always the core; a `mlx-vlm` "vision add-on" computes merged input embeddings | [unified MLX engine blog](https://lmstudio.ai/blog/unified-mlx-engine) (30 May 2025); @mlx `model_kit/batched_vision/` |
| Model-specific fixes | Small patch files per architecture (Qwen 3.5, Gemma 3n/4, ERNIE 4.5) and a Mistral pre-tokenizer fix | @mlx `model_kit/patches/`, `utils/fix_mistral_pre_tokenizer.py` |
| Portable Python runtime | python-build-standalone + "stacked" virtual environments sharing big layers (became `venvstacks`) | [MLX blog](https://lmstudio.ai/mlx) (8 Oct 2024) |
| Engine as a child server | mlx-engine has a private HTTP server (`--parallel-sessions`, key from `MLX_ENGINE_API_KEY`), so the core can run it as a separate process | @mlx `mlx_engine/server/__main__.py` (own reading; how the core uses it is **unverified**) |

## 5. Support matrix

| Area | Support | Notes / source |
|---|---|---|
| NVIDIA | Yes, llama.cpp CUDA 12 and CUDA 13 runtimes (CUDA 13 also on Windows ARM, 0.4.26) | changelog; NVIDIA says RTX 20 series and newer for CUDA 12.8 ([NVIDIA blog](https://blogs.nvidia.com/?p=80398)) |
| AMD | ROCm runtime (Radeon 8065S detection added 0.4.27); Vulkan for others | changelog |
| Intel / other GPUs | Vulkan runtime | changelog (no SYCL or OpenVINO runtime found, though `OpenVINO` is a format name in @js `RuntimeCommon.ts`) |
| Apple | Metal (llama.cpp) and MLX; Splash on M3+ with macOS 26.4+. Intel Macs: no | system requirements, 0.4.25 |
| CPU | x64 with AVX2 required; arm64 Linux and Windows on Snapdragon | system requirements |
| Formats | GGUF, MLX (safetensors folders); `yuzu` for Splash. Safetensors for CUDA: no (no vLLM engine released) | @js `ModelFormatName` |
| Models | Whatever llama.cpp and mlx-lm/mlx-vlm support: LLMs, VLMs, embeddings | engine repos |
| Parallel requests | GGUF: yes (llama.cpp ≥ 2.0.0 runtime). MLX text: yes (mlx-engine 1.0.0, LM Studio 0.4.2). MLX vision: yes (1.8.5) | docs say "MLX coming soon": the doc page is **out of date** vs changelog and code |
| Multi-GPU | GPU split config (`load.gpuSplitConfig`); no tensor parallel across machines | @js schema |
| Multi-node | No. LM Link lets one machine use another machine's models remotely, but each model runs on one box | [0.4.5 changelog](https://lmstudio.ai/changelog/lmstudio-v0.4.5) |

## 6. API and deployment

| Surface | Detail | Source |
|---|---|---|
| OpenAI-compatible | `GET /v1/models`, `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`, `/v1/decisions` | [OpenAI compat doc](https://lmstudio.ai/docs/developer/openai-compat) (checked 2026-11-26) |
| Anthropic-compatible | `POST /v1/messages` (0.4.1, so Claude Code can point at it) | [0.4.1](https://lmstudio.ai/changelog/lmstudio-v0.4.1) |
| Native REST | `POST /api/v1/chat`, stateful via `response_id` / `previous_response_id`; returns tokens/s and TTFT; model list/load/download/unload endpoints | [developer docs](https://lmstudio.ai/docs/developer), [0.4.0 blog](https://lmstudio.ai/blog/0.4.0) |
| Other | `/v1/systemone` (Jev-compatible) | 0.4.26 |
| SDKs | `@lmstudio/sdk` (TS) and `lmstudio` (Python) over **WebSocket** `ws://127.0.0.1:1234` | @js `lms-client/src/LMStudioClient.ts` |
| Auth | Optional bearer token (`LM_API_TOKEN` in examples) | developer docs |
| Server flags | `lms server start --port --bind --cors`; health probe `GET /lmstudio-greeting` | @lms `server.ts`, `createClient.ts` |
| Headless | `curl -fsSL https://lmstudio.ai/install.sh \| bash`, then `lms daemon up`; systemd startup guide | [headless doc](https://lmstudio.ai/docs/developer/core/headless) |
| Containers | No official Docker image found (**unverified**); the closed licence forbids offering it as a hosted service | app terms |
| Metrics | No Prometheus endpoint found; `lms log stream` shows request/response logs | [CLI docs](https://lmstudio.ai/docs/cli) |

## 7. Performance and weaknesses

There is **no official throughput benchmark** for LM Studio. Numbers below are vendor or blog
numbers; conditions are as stated by each source.

| Claim | Number | Conditions | Kind |
|---|---|---|---|
| MLX parallel chat speed-up, mlx-engine 1.7.0 → 1.8.5 | 37.60 s → 16.78 s wall (2.2×); 15.24 → 33.97 output tok/s | M3 Max 36 GB, Qwen3.6-27B MLX 4-bit, `parallel=4`, four short requests | Vendor ([blog](https://lmstudio.ai/blog/mlx-engine-agentic-workloads)) |
| MLX long-prompt extra RAM | +6.47 GB → +1.18 GB (82% less) | same, 32,876 input tokens | Vendor |
| MLX repeated-image request | 23.79 s → 6.88 s (3.5×), 3,584 tokens from cache | same, ~3,730 prompt tokens | Vendor |
| GGUF on RTX 5080 after CUDA graphs + FA | about 27% faster | DeepSeek-R1-Distill-Llama-8B Q4_K_M, batch 1, 4000 in / 200 out, FA on | Vendor (NVIDIA, [blog](https://blogs.nvidia.com/?p=80398), 8 May 2025); "up to 35%" and "up to 15%" have no setup |
| Llama 3.2 1B on M3 Max | about 250 tok/s | quant and prompt not stated | Vendor ([MLX blog](https://lmstudio.ai/mlx), Oct 2024) |
| MLX vs llama.cpp, same Mac | llama.cpp ~30% faster decode (34 vs 26.2 tok/s) and prefill (245 vs 190 tok/s) | M1 Max 64 GB, Qwen3.6-35B-A3B 8-bit vs Q8_0, raw engines, not LM Studio | Independent blog ([dev.to](https://dev.to/sleepyquant/mlx-vs-llamacpp-on-m1-max-with-35b-q8-the-honest-benchmark-3496)); year not stated |

**What this means.** On one machine LM Studio is about as fast as the engine it wraps. Under many
users it inherits llama.cpp's limits (see [llama-cpp.md](llama-cpp.md) section 7): fixed slot
count, a single loop, no preemption. The MLX path pauses all decodes while a new prompt is
prefilled (`prefill_batch_size=1`), which hurts inter-token latency under load (own reading,
not measured).

**Weaknesses**
- Closed core: you cannot read, patch or self-audit the server, scheduler or llama.cpp wrapper.
- Licence: internal business use only; no hosting as a service; no redistribution.
- No metrics endpoint, no official container, no multi-node serving.
- The engine lags upstream: runtime 2.50.0 = llama.cpp b11337, while upstream is at b12728
  (25 Nov 2026, from [llama-cpp.md](llama-cpp.md)). That is roughly 1,400 builds behind on
  2026-11-26 (rough count by build number).
- Docs drift: the parallel-requests page still says MLX is "coming soon".
- Installer is `curl … | bash` from the vendor; fine for a lab VM, weak for a hardened server.

## 8. Strengths, weaknesses, when to choose

| Strengths | Weaknesses |
|---|---|
| Best-in-class desktop UX: search, download, fit estimate, chat | Closed source, restrictive licence |
| Many engines behind one API; per-model engine version pinning | Speed and features capped by the engines it wraps; lags upstream |
| OpenAI + Anthropic + Responses APIs in one server | No metrics, no container, single node |
| MLX path is strong on Macs (open, MIT) | Concurrency is llama.cpp-class, not vLLM-class |
| Headless `llmster` + JIT load + idle unload | Some docs out of date |

**Choose it when:** one person or a small team wants local models with no setup, on a Mac or a
gaming PC, or needs a local OpenAI/Anthropic endpoint for a coding agent.
**Choose something else when:** you need many concurrent users (vLLM, SGLang), production
observability and containers, or the right to modify and ship the engine (llama.cpp, vLLM, ULIE).

## 9. What ULIE should take

Maps to [decisions.md](../../../decisions.md) D8-D21, [architecture.md](../../../design-history/architecture.md)
and [recommended-stack.md](../../recommended-stack.md). ULIE builds an engine; LM Studio is a
product layer. So most lessons are about **operator and user experience**, not kernels.

**Reuse (as is)**
| Item | How | ULIE decision |
|---|---|---|
| LM Studio itself | Not a benchmark baseline (it would just measure llama.cpp with a lag). Use it only as an **API-compatibility client test**: point its documented request shapes and the `openai` SDK at `ulie` | D16, D20, [ADR-0011](../../../adr/0011-openai-compatible-http-api.md), [ADR-0021](../../../adr/0021-testing-and-benchmarking-approach.md) |
| `lmstudio-community` GGUF uploads | Convenient test files for the GGUF reader (check each file's licence) | D15, [ADR-0010](../../../adr/0010-model-formats-safetensors-then-gguf.md) |
| Nothing from the closed core | Licence forbids reverse engineering; reading MIT repos is fine | D5, [ADR-0022](../../../adr/0022-licence-and-dependency-licence-policy.md) |

**Copy the idea (own code)**
| Idea | ULIE form | Decision |
|---|---|---|
| `lms load --estimate-only` / `--auto` | `ulie plan --model X` prints weights + KV + activations vs free memory before loading; reuse the same estimator for admission | [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md), architecture §4.4 |
| One typed config schema with engine scopes (`llm.load.llama.*`, `llm.load.mlx.*`) | One key tree, backend-specific sub-keys (`cuda.*`, `cpu.*`); unknown keys are errors | D18, [ADR-0013](../../../adr/0013-configuration-flags-env-yaml.md) |
| Health/greeting probe used by the CLI | `/ready` (503 while loading) + `ulie status` | D16 |
| Pin engine version per model | Record engine build id + kernel variant in every benchmark row and `/v1/models` metadata | [ADR-0021](../../../adr/0021-testing-and-benchmarking-approach.md) |
| Reasoning + tool-call parsing as a separate stage | Output parser stage after detokenize, per model family | D14, [ADR-0009](../../../adr/0009-model-architecture-registry-and-scope.md) |
| Disk KV checkpoints for models whose cache cannot be trimmed (hybrid, sliding window) | Note for the per-layer cache spec: hybrid models need checkpoints, not prefix trimming. After v1 | D14, [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| Engine as a child server with its own key | Matches the v1.0 front-end + engine-worker split | D17, [ADR-0012](../../../adr/0012-staged-process-model.md) |

**Do differently**
| LM Studio | ULIE | Why / decision |
|---|---|---|
| Closed core, internal-use licence | Apache-2.0, everything readable | D5, [ADR-0022](../../../adr/0022-licence-and-dependency-licence-policy.md) |
| Wraps other engines | Own engine, own scheduler and KV | D1, D10 |
| MLX: new prompt pauses all decodes | Token-budget step with chunked prefill mixed into decode steps | [ADR-0017](../../../adr/0017-token-budget-step-scheduler.md) |
| JIT load + idle evict + many models in one process | One model per process in v1; restart to change model | D17 (simpler; multi-model later) |
| SDK over WebSocket | HTTP + SSE only; `openai` SDK is the SDK | D16 |
| No metrics, no image | Prometheus `/metrics` and Docker images as Musts | D19, [ADR-0019](../../../adr/0019-observability-metrics-and-profiling-markers.md), [ADR-0014](../../../adr/0014-deployment-and-hosting.md) |
| `curl \| bash` installer | Signed release binaries + images with SBOM | [ADR-0020](../../../adr/0020-security-model.md), [ADR-0018](../../../adr/0018-build-and-dependencies.md) |

**Open question:** is a "fit estimate" worth a v1 Should in the PRD? It is cheap once the KV
estimator exists and it is the feature users mention most. Owner to decide.

## 10. Hands-on study plan

Goal: see the product layer and the MLX scheduler code, and learn what "wrapping llama.cpp" costs.
About 4 hours. Owner machine is Linux x64 with AVX2 (supported). Kaggle T4 also works because
`llmster` installs on Linux without the GUI. Model keys below (`qwen/qwen3-0.6b`) are
**unverified**: run `lms get qwen3 0.6b` and copy the key it prints.

**Step 1: install headless on the CPU box (20 min).** Do this in a throwaway VM or container if
you prefer, since the installer is `curl | bash`.
```bash
curl -fsSL https://lmstudio.ai/install.sh | bash
lms daemon up
lms runtime ls            # which engines and versions are installed
lms runtime survey        # what hardware each engine sees
lms get qwen/qwen3-0.6b   # pick the GGUF Q8_0 file when asked
lms load qwen/qwen3-0.6b --estimate-only
```
Write down the memory estimate. Compare it with your own math: weights + 2 × layers × kv_heads ×
head_dim × context × bytes.

**Step 2: serve and call it (20 min).**
```bash
lms load qwen/qwen3-0.6b --gpu off --context-length 4096 --parallel 4 --identifier q06
lms server start --port 1234
curl -s localhost:1234/v1/models | python3 -m json.tool
curl -s localhost:1234/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"q06","messages":[{"role":"user","content":"Say hi in 5 words"}],"stream":true}'
curl -s localhost:1234/api/v1/chat -H 'Content-Type: application/json' \
  -d '{"model":"q06","input":"Name 3 primes"}'   # field names: check the REST v1 doc first
lms log stream   # in a second terminal, to see the rendered prompt
```
Check: what does the rendered chat template look like? Where do `<think>` tokens go?

**Step 3: parallel test vs raw llama-server (60 min).** Use the same GGUF file for both.
```bash
pip install openai
cat > /tmp/par.py <<'EOF'
import asyncio, sys, time
from openai import AsyncOpenAI
c = AsyncOpenAI(base_url=sys.argv[1], api_key="x")
async def one():
    t = time.time(); n = 0
    s = await c.chat.completions.create(model=sys.argv[2], stream=True, max_tokens=128,
        messages=[{"role": "user", "content": "Write a short story about a cat."}])
    async for ch in s: n += 1
    return n, time.time() - t
async def main(k):
    t = time.time(); r = await asyncio.gather(*[one() for _ in range(k)])
    print(k, "users:", round(sum(x[0] for x in r) / (time.time() - t), 1), "chunks/s")
for k in (1, 2, 4, 8): asyncio.run(main(k))
EOF
python3 /tmp/par.py http://localhost:1234/v1 q06
lms server stop
# raw llama.cpp, same file (path from `lms ls --json` or ~/.lmstudio/models)
llama-server -m <same.gguf> -c 16384 -np 4 -t 6 --port 8080 &
python3 /tmp/par.py http://localhost:8080/v1 any
```
Expect near-equal numbers at 1 user and the same flat curve past 4. Record both llama.cpp builds.

**Step 4: on Kaggle T4 (45 min).** Same install in a notebook cell (`!curl … | bash`, then
`!~/.lmstudio/bin/lms …`; path **unverified**, check the installer output). Load with
`--gpu max`, run `par.py` again, and note which CUDA runtime `lms runtime ls` picked.

**Step 5: read the open MLX scheduler (60 min, no Mac needed).**
```bash
git clone --depth 1 https://github.com/lmstudio-ai/mlx-engine
less mlx-engine/mlx_engine/model_kit/batched_model_kit.py   # _generate(): queue → BatchGenerator
less mlx-engine/mlx_engine/cache_wrapper.py                 # prefix reuse, LRU history
less mlx-engine/mlx_engine/generate.py                      # load_model(): batched vs sequential
```
Write 10 lines: how does a new request join the batch, and what happens to running decodes?
Compare with ULIE's [ADR-0017](../../../adr/0017-token-budget-step-scheduler.md).

**Step 6: read the config schema (30 min).**
```bash
git clone --depth 1 https://github.com/lmstudio-ai/lmstudio-js
grep -n 'scope("' lmstudio-js/packages/lms-kv-config/src/schema.ts
```
List which load keys ULIE's YAML will need (context length, KV dtype, parallel, mmap).

## 11. Quiz

1. Which parts of LM Studio are open source, and under what licence?
2. When you send a GGUF request to LM Studio's server, which code actually does the batching?
3. In mlx-engine, what happens to running decodes when a new prompt arrives, and why does it matter?
4. Why does LM Studio need disk KV checkpoints for Qwen 3.5 and Gemma 4, when plain prefix trimming
   works for Llama?
5. Why is LM Studio a poor benchmark baseline for ULIE, and what is it good for instead?
6. Name two LM Studio user-experience ideas ULIE should copy, with the ADR each touches.

<details>
<summary>Answers</summary>

1. mlx-engine, the `lms` CLI, `lmstudio-js` and `lmstudio-python`, all MIT. The app, `llmster`
   and the llama.cpp wrapper are proprietary.
2. llama.cpp's continuous batching (slots + unified KV), adopted inside LM Studio's closed
   "llm-engine". Default 4 parallel predictions; extra requests queue.
3. `BatchGenerator` runs with `prefill_batch_size=1`: decode stops, the new prompt is prefilled, then
   it joins the batch. Running users see a pause (worse inter-token latency). ULIE's token-budget
   scheduler mixes chunks of prefill into decode steps to avoid this.
4. Hybrid (linear-attention or SSM) layers keep a running state, and sliding-window layers drop old
   tokens, so you cannot cut the cache back to an earlier position. You must save a snapshot at that
   position (every 256 tokens) and restore it.
5. It wraps llama.cpp at an older build, so it would measure llama.cpp with a lag, and its core is
   closed. It is useful as a client-compatibility check and as a UX reference.
6. Any two: memory-fit estimate (`--estimate-only`, ADR-0016); one typed config tree with backend
   scopes (ADR-0013); engine build id pinned in results (ADR-0021); separate reasoning/tool-call
   parser stage (ADR-0009); engine as a child process with its own key (ADR-0012).
</details>

## 12. Sources
All checked 2026-11-26.

| # | Source | Used for |
|---|---|---|
| 1 | [LM Studio changelog](https://lmstudio.ai/changelog/lmstudio) | Versions 0.4.22-0.4.29 and dates |
| 2 | [0.4.26 notes](https://lmstudio.ai/changelog/lmstudio-v0.4.26), [0.4.29 notes](https://lmstudio.ai/changelog/lmstudio-v0.4.29), [0.4.2 notes](https://lmstudio.ai/changelog/lmstudio-v0.4.2), [0.4.1](https://lmstudio.ai/changelog/lmstudio-v0.4.1), [0.4.5](https://lmstudio.ai/changelog/lmstudio-v0.4.5) | llama.cpp runtime 2.50.0 = b11337, endpoints, MLX batching, `/v1/messages`, LM Link |
| 3 | [Introducing LM Studio 0.4.0](https://lmstudio.ai/blog/0.4.0) (28 Jan 2026) | llmster, parallel requests, unified KV, REST v1 |
| 4 | [Parallel requests doc](https://lmstudio.ai/docs/app/advanced/parallel-requests) | Default 4, engine support (outdated MLX line) |
| 5 | [Developer docs](https://lmstudio.ai/docs/developer), [OpenAI compat](https://lmstudio.ai/docs/developer/openai-compat), [headless](https://lmstudio.ai/docs/developer/core/headless), [CLI](https://lmstudio.ai/docs/cli) | API surface, install, commands |
| 6 | [System requirements](https://lmstudio.ai/docs/app/system-requirements) | Platforms |
| 7 | [App terms](https://lmstudio.ai/app-terms) (23 Aug 2026) | Licence limits |
| 8 | [LM Studio + MLX blog](https://lmstudio.ai/mlx) (8 Oct 2024) | mlx-engine design, Python runtime, 250 tok/s claim |
| 9 | [Unified MLX engine blog](https://lmstudio.ai/blog/unified-mlx-engine) (30 May 2025) | Vision add-on design |
| 10 | [MLX engine for agentic workloads](https://lmstudio.ai/blog/mlx-engine-agentic-workloads) (5 Jun 2026) | Disk checkpoints, 1.8.5 benchmarks |
| 11 | [NVIDIA blog on LM Studio 0.3.15](https://blogs.nvidia.com/?p=80398) (8 May 2025) | CUDA graphs / FA claims |
| 12 | [dev.to MLX vs llama.cpp on M1 Max](https://dev.to/sleepyquant/mlx-vs-llamacpp-on-m1-max-with-35b-q8-the-honest-benchmark-3496) | Independent engine comparison |
| 13 | Source clones: [mlx-engine @8142de9](https://github.com/lmstudio-ai/mlx-engine/tree/8142de9), [lms @138dcff](https://github.com/lmstudio-ai/lms/tree/138dcff), [lmstudio-js @8142147](https://github.com/lmstudio-ai/lmstudio-js/tree/8142147), [lmstudio-python @1679683](https://github.com/lmstudio-ai/lmstudio-python/tree/1679683) | All "own reading" pointers, licences, versions, port 1234, WebSocket SDK, config schema, `vllm` scope |
