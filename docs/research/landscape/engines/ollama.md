# Engine deep dive: Ollama

**Status:** researched 2026-11-26 (draft, awaiting owner review). Source code was read from a
shallow clone of `main` at commit
[`784dd54`](https://github.com/ollama/ollama/commit/784dd544291825e8f5f064672dc2bd7f4d9345ed)
(committed 2026-11-25), called "@784dd54" below. Links to code are pinned to that commit.
"Own reading" means I read the code myself; nobody else has confirmed it. "Vendor claim" means
Ollama says it and nobody independent has checked it.

**Big change since our earlier notes.** Older notes (for example
[../../domains/reliability.md](../../domains/reliability.md)) describe Ollama with its own Go engine
over GGML. That is no longer true on `main`. Since v0.30 (13 May 2026) **every GGUF model runs in
an upstream llama.cpp `llama-server` subprocess**, and the Go "Ollama engine" runner is gone. An
**MLX runner** (Go over Apple's MLX) serves MLX-format models, mainly on Apple silicon. Details in
sections 3 and 4.

## 1. Plain-English summary
- **What it is.** A local LLM manager and server. One command (`ollama run qwen3`) downloads a
  model, picks how to fit it on your hardware, starts it, and gives you a chat prompt and an HTTP
  API on port 11434.
- **It is mostly a manager, not a kernel engine.** Ollama's own code (Go, about 180k lines) is the
  CLI, the HTTP API, the model registry client, the scheduler that loads and unloads models, and
  prompt rendering. The math runs in a child process: llama.cpp's `llama-server` for GGUF, or
  Ollama's MLX runner.
- **Heritage.** 2023-2024: a C++ server built on llama.cpp. May 2025: a "new engine" in Go that
  called GGML directly, model by model. May 2026 (v0.30): back to llama.cpp, now as the unmodified
  `llama-server` binary plus a small patch layer, pinned to a build number (`b12651` today).
- **Its best ideas are UX ideas.** Docker-like model names (`qwen3:0.6b`), a registry with
  content-addressed blobs, a `Modelfile` to package a model with its template and defaults,
  automatic GPU/CPU placement, and models that unload themselves after 5 idle minutes.
- **Multi-model by design.** Several models can be loaded at once (default 3 per GPU). When memory
  runs out, idle models are evicted. Each model is its own process, so a crash kills one model, not
  the server.
- **It is not built for many users.** On the llama.cpp path each model handles **1 request at a
  time by default**. A 2025 Red Hat test found Ollama peaking at 41 output tokens/s against
  vLLM's 793 on one A100 (older Ollama version; see section 7).
- **For ULIE:** copy the memory-fit and "explain where the model went" UX, the OOM-retry habit and
  the registry ideas we need later; do not copy multi-model management (a PRD Won't), log-scraping
  for memory, or the 1-request default.

**Everyday analogy.** Ollama is a **coffee-pod machine**. You pick a pod by name (`qwen3:0.6b`),
press one button, and get a decent cup. The machine knows how much water each pod needs and keeps
the last few pods warm. But inside, the brewing unit is bought in (llama.cpp), and it makes one cup
at a time. A café (vLLM) brews for a queue of customers. ULIE is learning to build the brewing unit
itself, and can still borrow the machine's friendly buttons.

## 2. Facts
| Item | Value | Source |
|---|---|---|
| Maker | Ollama (company); open-source project `ollama/ollama` | [repo](https://github.com/ollama/ollama) (checked 2026-11-26) |
| Licence | MIT ("Copyright (c) Ollama") | [LICENSE @784dd54](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/LICENSE) (checked 2026-11-26) |
| Languages | Go 1.26 (server, CLI, scheduler, MLX runner); C/C++ only in the patch layer and cgo glue; TypeScript/React desktop app; inference kernels come from llama.cpp (C/C++/CUDA/HIP/Metal/Vulkan) and MLX | own count @784dd54: 1,179 `.go`, 108 `.ts/.tsx`, 7 `.c/.cpp` files; `go.mod` says `go 1.26.10` |
| Latest version | **v0.40.18, 24 Nov 2026** (bumps llama.cpp to b12651, drops JetPack 5) | [releases](https://github.com/ollama/ollama/releases) (checked 2026-11-26) |
| Pinned engines | llama.cpp `b12651` (`LLAMA_CPP_VERSION`), MLX at a pinned commit (`MLX_VERSION`) | files at repo root @784dd54 |
| Activity | 188k stars, 19.2k forks, 6,019 commits, 2.7k open issues, 2.1k open PRs; 10 releases between 22 Oct and 24 Nov 2026 | [repo](https://github.com/ollama/ollama), [releases](https://github.com/ollama/ollama/releases) (checked 2026-11-26) |
| Main use | Local, single-user or small-team use on laptops, desktops and workstations; backend for coding agents and desktop apps | [Red Hat](https://developers.redhat.com/articles/2025/08/08/ollama-vs-vllm-deep-dive-performance-benchmarking) (checked 2026-11-26) |
| Extras | Paid "cloud models" (same API, run on Ollama's servers), `ollama launch` for coding tools, speech and image models | [blog index](https://ollama.com/blog) (checked 2026-11-26; vendor) |

## 3. Architecture

```
 clients: ollama CLI, desktop app, curl, OpenAI SDK, Anthropic SDK, coding agents
        │ HTTP on 127.0.0.1:11434 (gin router)
 ┌──────▼──────────────────────────────────────────────────────────────────┐
 │ ollama serve  (one Go process)                                          │
 │  server/routes.go   /api/* native API, /v1/* OpenAI, /v1/messages       │
 │  middleware/        OpenAI / Anthropic / Responses → native request     │
 │  template/ + model/renderers, model/parsers  (prompt in, tools/think out)│
 │  server/sched.go    Scheduler: pending queue (max 512), load/evict,     │
 │                     keep_alive timers, memory fit, OOM retry            │
 │  manifest/ + server/download.go   registry client, sha256 blob store    │
 │  discover/          GPU/CPU discovery (probes ggml backends)            │
 └──────┬───────────────────────────────┬──────────────────────────────────┘
        │ HTTP to 127.0.0.1:<random>    │ HTTP to 127.0.0.1:<random>
 ┌──────▼─────────────────────┐  ┌──────▼──────────────────────────────┐
 │ llama-server (child, 1/model)│  │ `ollama runner` = MLX runner (child)│
 │ upstream llama.cpp b12651  │  │ mlxrunner/: own scheduler, prefix   │
 │ + llama/compat patch layer │  │ trie cache, MTP/DFlash speculation  │
 │ slots, KV, --fit, kernels  │  │ MLX kernels (Metal; CUDA path too)  │
 └──────┬─────────────────────┘  └──────┬──────────────────────────────┘
        ▼                               ▼
   CPU / CUDA / ROCm / Vulkan / Metal    Apple GPU (Metal) / NVIDIA (MLX CUDA)
 disk: ~/.ollama/models/{manifests,blobs/sha256-…}  (OLLAMA_MODELS)
```

**Life of a chat request (GGUF model, own reading @784dd54):**

| # | Where | What happens |
|---|---|---|
| 1 | `routes.go` | `POST /api/chat` (or `/v1/chat/completions`, translated by `middleware/`) arrives. The model name is resolved to a local manifest; a cloud model is proxied instead |
| 2 | `sched.go` `getRunner` | The request joins the `pending` channel. If 512 are already waiting: error "server busy" |
| 3 | `sched.go` `processPending` | If the model is loaded with the same options, reuse it. If not: find GPUs, check memory, evict idle models if needed, then `load` |
| 4 | `llama_server.go` `startLlamaServer` | Pick a free port, start `llama-server --model <blob> --host 127.0.0.1 --port N --offline --no-webui -c num_ctx×num_parallel -np num_parallel …`. Parse its log for memory lines. Poll `/health` until ready |
| 5 | `llama_server.go` `Chat` / `Completion` | Models with an Ollama renderer or a Go `TEMPLATE` get the prompt built in Go and sent to `/completion`. Others send messages to llama-server's `/v1/chat/completions` and let its Jinja engine apply the GGUF template |
| 6 | llama-server | Slot assignment, prompt cache reuse, continuous batching, sampling |
| 7 | Go side | Streamed chunks pass through model parsers (thinking, tool calls), become NDJSON (native) or SSE (OpenAI) for the client |
| 8 | `sched.go` `processCompleted` | Reference count drops; a timer starts (`keep_alive`, default 5 min). When it fires, the child process is stopped |

## 4. Key techniques and how Ollama implements them

All pointers are @784dd54 ([tree](https://github.com/ollama/ollama/tree/784dd544291825e8f5f064672dc2bd7f4d9345ed)).

**4.1 One child process per loaded model.** `llm.LlamaServer` is a Go interface (`Load`,
`Completion`, `Chat`, `Embedding`, `Tokenize`, `MemorySize`, `VRAMByGPU`, `Pid`, `HasExited`, …) in
[`llm/server.go` L59](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/llm/server.go#L59).
Its comment at L104 says it plainly: "All GGUF models are served via the upstream llama-server
subprocess." The launcher
([`llm/llama_server.go` L402](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/llm/llama_server.go#L402))
binds a free port on 127.0.0.1 and passes a minimal flag set, "let llama-server auto-detect the
rest" (layers `-ngl auto`, threads, flash attention). The MLX runner is the same `ollama` binary
started as `ollama runner --model … --port … --ctx-size …`
([`mlxrunner/client.go` L475](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/mlxrunner/client.go#L475)).
*Why it matters:* a crash or OOM in C++ code kills one child, never the API server.

**4.2 Multi-model scheduler.** [`server/sched.go`](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/server/sched.go)
(1,853 lines) runs two goroutines: `processPending` and `processCompleted`.
- Queue cap: `OLLAMA_MAX_QUEUE`, default 512; beyond it `ErrMaxQueue` ("server busy")
  ([L120](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/server/sched.go#L120)).
- Loaded models: `OLLAMA_MAX_LOADED_MODELS`, default `3 × number of GPUs` (3 on CPU)
  ([L118](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/server/sched.go#L118),
  [FAQ](https://docs.ollama.com/faq) checked 2026-11-26).
- Parallel requests per model: `OLLAMA_NUM_PARALLEL`; unset means **1** on llama.cpp; MLX on Metal
  picks 8/4/2/1 from free memory
  ([L546](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/server/sched.go#L546),
  [`mlxrunner/parallel.go` L24](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/mlxrunner/parallel.go#L24)).
  Older versions defaulted to 4 (the Red Hat test in section 7 used that).
- Idle unload: `keep_alive` per request or `OLLAMA_KEEP_ALIVE`, default 5 minutes; `-1` keeps
  forever, `0` unloads at once
  ([`envconfig/config.go` L129](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/envconfig/config.go#L129)).
- A reload happens when a request changes load-time options (context size, GPU count, …):
  `needsReload` / `reloadReason`.

**4.3 Memory estimation and placement (three layers).** Own reading.
1. **Default context from VRAM tier**, decided once at start-up: under 23 GiB total VRAM → 4,096
   tokens; 23-47 GiB → 32,768; 47 GiB+ → 262,144
   ([`server/routes.go` L2586](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/server/routes.go#L2586),
   [context-length doc](https://docs.ollama.com/context-length) checked 2026-11-26). A CPU-only
   box gets 4k.
2. **A coarse prediction** for placement: `PredictServerVRAM` = file size + f16 KV
   (`2 × layers × kv_heads × head_dim × ctx × 2 bytes`)
   ([L2918](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/llm/llama_server.go#L2918)).
   It picks a GPU or GPU group (`selectLlamaServerPlacement`), the batch size
   (`automaticGenerationBatch`) and whether to disable mmap under host memory pressure.
3. **The real fit is llama.cpp's**: `llama-server` runs its own `--fit` logic and offloads as many
   layers as fit. Ollama then **parses llama-server's log lines** with regexes ("CUDA0 KV buffer
   size = … MiB", "offloaded 28/29 layers to GPU", "N overflowing") to learn true per-device usage
   ([`memoryParsingWriter` L3009](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/llm/llama_server.go#L3009)).
   That is how `ollama ps` can show "100% GPU" or "48%/52% CPU/GPU".
- **OOM handling:** if a load fails with OOM, the scheduler shrinks an automatic `num_ctx` one tier
  (`reduceAutoNumCtxForLoadOOM`, L808) or evicts the other loaded models, and **retries once**
  (`oomRetryAttempted`, L41); a second failure is returned to the client.
- **Context math:** the `-c` flag is `num_ctx × num_parallel`, so 4 parallel slots of 2k need an 8k
  KV cache ([FAQ](https://docs.ollama.com/faq)).

**4.4 Registry and Modelfile (Docker ideas applied to models).**
- **Names:** `[host/][namespace/]model[:tag]`, default host `registry.ollama.ai`, namespace
  `library`, tag `latest` ([`types/model/name.go` L39](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/types/model/name.go#L39)).
- **Manifests:** Docker distribution manifest v2 JSON whose layers have Ollama media types:
  `…image.model` (GGUF), `.projector`, `.adapter`, `.template`, `.system`, `.params`, `.license`,
  `.messages`, `.tensor` (MLX) ([`manifest/layer.go` L22-36](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/manifest/layer.go#L22)).
  A **manifest list** (`application/vnd.ollama.manifest.list.v2+json`) holds one variant per runner,
  `ggml` or `mlx`, and the client picks one; old `ollama`-runner manifests are rejected
  ([`manifest/manifest.go` L32-36](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/manifest/manifest.go#L32)).
- **Blobs** are stored once by sha256 under `~/.ollama/models/blobs`, so two tags sharing weights
  cost disk once. Downloads use up to 16 parallel ranges of 100 MB-1 GB
  ([`server/download.go` L101](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/server/download.go#L101)).
- **Modelfile** commands: `FROM` (required: registry model, GGUF file, split-GGUF wildcard or a
  safetensors folder), `PARAMETER`, `TEMPLATE` (Go `text/template`), `SYSTEM`, `ADAPTER`,
  `LICENSE`, `MESSAGE`, `CAPABILITY`, `REQUIRES`
  ([modelfile doc](https://docs.ollama.com/modelfile), [import doc](https://docs.ollama.com/import), checked 2026-11-26).
  `ollama create` turns a Modelfile into layers; it does not quantize GGUF ("use llama-quantize").
- **Security lesson:** the digest field once allowed path traversal on `/api/pull`
  (CVE-2024-37032 "Probllama", fixed in 0.1.34)
  ([Wiz](https://www.wiz.io/blog/probllama-ollama-vulnerability-cve-2024-37032), checked 2026-11-26).

**4.5 Two prompt paths.** Comment at the top of
[`llm/llama_server.go`](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/llm/llama_server.go#L1):
models with an Ollama **renderer/parser** (Go code per family in `model/renderers`,
`model/parsers`: Qwen, Gemma 4, GLM, DeepSeek, LFM, …), Harmony (gpt-oss) or a Go `TEMPLATE` are
rendered in Go and sent to `/completion`; the rest use llama-server's Jinja chat template via
`/v1/chat/completions`. Structured output passes `json_schema` or a GBNF `grammar` to llama-server.

**4.6 Compatibility patch layer.** Published Ollama GGUFs made for the old Go engine do not always
match llama.cpp's metadata or tensor names. [`llama/compat/`](https://github.com/ollama/ollama/tree/784dd544291825e8f5f064672dc2bd7f4d9345ed/llama/compat)
is "a temporary in-process compatibility layer" applied as a CMake `PATCH_COMMAND` that renames
keys and repacks tensors in memory at load. Every llama.cpp bump must re-check launch flags, log
line formats, SSE shapes and these patches ([`llama/README.md`](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/llama/README.md)).

**4.7 MLX runner (own code, about 48k lines of Go).** Own scheduler and batching
([`mlxrunner/scheduler.go`](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/mlxrunner/scheduler.go)),
a **compressed prefix trie** whose nodes hold per-layer KV snapshots paged in and out of live MLX
arrays, with special rules for recurrent and sliding-window layers
([`prefix_cache.go`](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/mlxrunner/prefix_cache.go#L1)),
and speculative decoding with MTP heads and DFlash drafts (`mtp.go`, `dflash.go`). This is
Ollama's remaining "own engine". Apple silicon is the main target; release notes also mention MLX
on NVIDIA ([v0.40.4](https://github.com/ollama/ollama/releases?q=llama-server&expanded=true), checked 2026-11-26).

**4.8 Heritage in one table.**
| Period | Engine for GGUF | Source |
|---|---|---|
| 2023 - Oct 2024 | llama.cpp's example server built into Ollama (`llm/ext_server`) | [v0.3.13 notes](https://github.com/ollama/ollama/releases?q=llama-server&expanded=true) |
| Oct 2024 - 2025 | Go subprocess runner over llama.cpp via cgo | same |
| May 2025 - May 2026 | "New engine": Go calling GGML directly, model code per family, per-model attention config, image cache | [blog 15 May 2025](https://ollama.com/blog/multimodal-models) |
| Mar 2026 → | MLX engine on Apple silicon (preview, then default for MLX models) | [blog index](https://ollama.com/blog) |
| May 2026 (v0.30) → | Upstream `llama-server` subprocess for all GGUF; Go engine removed | [v0.30.0](https://github.com/ollama/ollama/releases/tag/v0.30.0), [GGUF blog 5 Jun 2026](https://ollama.com/blog/gguf), `llm/server.go` L104 |

All checked 2026-11-26. The exact release that deleted the Go engine is **unverified**: the v0.30
notes say "improved compatibility and performance using llama.cpp" but do not say "removed".

## 5. Support matrix
| Area | Support @784dd54 / v0.40.18 | Source |
|---|---|---|
| OS | Linux (x86-64, arm64), macOS, Windows; Docker image `ollama/ollama` | [linux doc](https://docs.ollama.com/linux), [docker doc](https://docs.ollama.com/docker) |
| NVIDIA | Compute capability 5.0+, driver 550+ (5.0-6.2 need 570+); **T4 (7.5) listed** | [gpu doc](https://docs.ollama.com/gpu) |
| AMD | ROCm on Linux incl. MI300X (gfx942), MI350X; fewer cards on Windows | [gpu doc](https://docs.ollama.com/gpu) |
| Intel / others | Vulkan, on by default since v0.30 | [GGUF blog](https://ollama.com/blog/gguf) |
| Apple | Metal (llama.cpp) and MLX | [gpu doc](https://docs.ollama.com/gpu) |
| CPU | Yes, via llama.cpp CPU backend (AVX2 etc. picked at run time by ggml) | llama.cpp note |
| Formats | GGUF (single or split), safetensors folder on import, MLX tensors; no PyTorch pickle | [import doc](https://docs.ollama.com/import) |
| Quantization | Whatever GGUF carries (Q4_K_M, Q8_0, …); KV cache `f16`/`q8_0`/`q4_0` via `OLLAMA_KV_CACHE_TYPE`; MLX NVFP4/MXFP8 paths | `envconfig`, `mlx/` |
| Features | Chat, completion, embeddings, vision, tools, thinking, structured output, speculative decoding (MTP, EAGLE3, DFlash), speech, logprobs | releases, `llm/llama_server.go` |
| Multi-GPU | Layer split across GPUs by llama.cpp; `OLLAMA_SCHED_SPREAD` to spread; no tensor parallel across nodes | [FAQ](https://docs.ollama.com/faq) |

## 6. API and deployment
| Item | Detail |
|---|---|
| Native API | `/api/generate`, `/api/chat`, `/api/embed`, `/api/pull`, `/api/push`, `/api/create`, `/api/show`, `/api/tags`, `/api/ps`, `/api/copy`, `/api/delete`, `/api/version`. Streams **NDJSON**, not SSE. Final chunk has `eval_count`, `eval_duration`, `prompt_eval_*`, `load_duration` |
| Compatible APIs | OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`, `/v1/responses`, audio; Anthropic `/v1/messages` ([routes L2401-2459](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/server/routes.go#L2401)) |
| Health | `GET /` returns "Ollama is running"; no separate readiness route; **no Prometheus `/metrics`** (own grep @784dd54, none found) |
| Config | Environment variables only for the server (`OLLAMA_HOST`, `OLLAMA_MODELS`, `OLLAMA_KEEP_ALIVE`, `OLLAMA_NUM_PARALLEL`, `OLLAMA_MAX_LOADED_MODELS`, `OLLAMA_MAX_QUEUE`, `OLLAMA_CONTEXT_LENGTH`, `OLLAMA_FLASH_ATTENTION`, `OLLAMA_KV_CACHE_TYPE`, …), set with systemd overrides on Linux; `ollama serve --help` lists them |
| Security | Binds 127.0.0.1 by default; no server-side API keys; docs say use a proxy to expose it ([FAQ](https://docs.ollama.com/faq)). Exposed servers are common: Cisco Talos found 1,100+ in 2025 ([Cisco](https://blogs.cisco.com/security/detecting-exposed-llm-servers-shodan-case-study-on-ollama)); SentinelLABS/Censys reported 175,000+ in Jan 2026 ([The Hacker News](https://thehackernews.com/2026/01/researchers-find-175000-publicly.html)) (both checked 2026-11-26; counting methods differ) |
| Install | `curl -fsSL https://ollama.com/install.sh \| sh` (needs sudo; installs to `/usr`, creates a systemd service) or tarball; Docker `ollama/ollama` with `--gpus=all` |

## 7. Performance (sourced) and weaknesses
| Claim | Conditions | Kind | Source |
|---|---|---|---|
| vLLM peak **793** output tok/s vs Ollama **41**; P99 latency 80 ms vs 673 ms | 1× A100-PCIe-40GB, Llama 3.1 8B FP16, vLLM 0.9.1 vs **Ollama 0.9.2** (old engine), GuideLLM 0.2.1, 1-256 users, 300 s; Ollama default 4 parallel, tuned to `OLLAMA_NUM_PARALLEL=32` | Independent (Red Hat) | [Red Hat, 8 Aug 2025](https://developers.redhat.com/articles/2025/08/08/ollama-vs-vllm-deep-dive-performance-benchmarking) (checked 2026-11-26) |
| Ollama throughput flat as users grow; TTFT rises sharply; ITL erratic when tuned | same test | Independent | same |
| v0.30 "up to 20% faster" on NVIDIA | Gemma 4 26B Q4_K_M, RTX 5090; baseline version not stated | **Vendor claim** | [Ollama GGUF blog, 5 Jun 2026](https://ollama.com/blog/gguf) (checked 2026-11-26) |
| Since v0.30, GGUF speed ≈ llama.cpp's (same binary), minus an extra local HTTP hop and Go parsing | none measured | **Unverified** reasoning; measure in section 10 | own reading |

**Weaknesses (own reading unless linked).**
- **1 request per model by default** on llama.cpp; raising it multiplies KV memory (`-c = ctx × np`).
- **4k default context under 24 GiB VRAM** (all CPU-only and T4/L4 users). The docs themselves say
  agents need 64k+ ([context-length doc](https://docs.ollama.com/context-length)).
- **Memory accounting by parsing another program's logs.** Each llama.cpp bump can break the
  regexes; the project lists log lines as a "contract" to re-check ([`llama/README.md`](https://github.com/ollama/ollama/blob/784dd544291825e8f5f064672dc2bd7f4d9345ed/llama/README.md)).
- **Two engines, two template systems, a patch layer**: lots of glue to keep in step.
- **No metrics endpoint, no API keys**, env-only config: fine on a laptop, weak for a shared server.
- **Model swaps cost seconds.** A cold load re-reads GBs from disk and restarts a process; changing
  `num_ctx` per request forces a reload.

## 8. Strengths, weaknesses, when to choose it
| Strengths | Weaknesses |
|---|---|
| Best first-run UX in the field: one binary, one command, model names like Docker | Throughput flat under concurrency; 1 slot per model by default |
| Automatic GPU/CPU fit, visible in `ollama ps` | Memory fit depends on log scraping and a coarse formula |
| Several models, idle unload, crash isolation per model | Not a kernel or scheduler innovator for GGUF any more: it rides llama.cpp |
| Wide hardware: CUDA, ROCm, Vulkan, Metal, MLX, CPU | No `/metrics`, no auth, env-var config |
| Native + OpenAI + Anthropic APIs; huge client ecosystem | Small default context surprises users |
| Registry with dedup blobs and manifest lists per runner | Format/glue churn (engine changed three times in three years) |

**Choose Ollama** for a laptop or workstation, a dev box serving one person or a small team, or
when you want many models on hand and swap between them. **Choose vLLM/SGLang** for many
concurrent users on datacenter GPUs. **Choose plain llama.cpp** when you want the same engine with
every knob exposed and no extra layer.

## 9. What ULIE should take

Maps to [decisions.md](../../../decisions.md) D8-D21, [architecture.md](../../../design-history/architecture.md),
[ADRs](../../../adr/) and the PRD's NG-18 (one model per server, no hot swap:
[goals-and-non-goals](../../../prd/goals-and-non-goals.md)).

**Reuse (as is)**
| Item | How | ULIE decision |
|---|---|---|
| Ollama itself | A **UX baseline** in benchmark write-ups: "same GGUF, same box, Ollama vs ULIE", with `OLLAMA_NUM_PARALLEL` and `num_ctx` recorded. Not a required D20 baseline (it is llama.cpp underneath) | D20, [ADR-0021](../../../adr/0021-testing-and-benchmarking-approach.md) |
| Ollama's registry GGUFs | Free, ready test files for our GGUF reader (D15); read blob path via `ollama show --modelfile` | D15, [ADR-0010](../../../adr/0010-model-formats-safetensors-then-gguf.md) |

**Copy the idea (own code)**
| Idea | ULIE form | Decision |
|---|---|---|
| Show where the model went (`ollama ps`: size, % GPU/CPU, context, unload time) | `ulie info` / startup log line: weights, KV, workspace per device, max context, max concurrent seqs | [ADR-0019](../../../adr/0019-observability-metrics-and-profiling-markers.md) |
| Default context chosen from memory, not a fixed 4k | Estimator picks the largest context that fits `max_num_seqs`, prints it, flag overrides | [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| On load OOM: shrink automatic context one tier and retry once, then fail with a clear message | Same rule at start-up, only for auto-chosen values; explicit flags fail fast | D17, [ADR-0012](../../../adr/0012-staged-process-model.md) |
| C++ engine in a child process, front outlives it | Already our v1.0 worker mode | D17, ADR-0012 |
| Bounded queue with a clear "busy" error | Ours returns 503 + Retry-After (Ollama returns a plain error) | [ADR-0017](../../../adr/0017-token-budget-step-scheduler.md) |
| Content-addressed blobs + manifest per variant | If ULIE ever downloads models (post-v1), store by sha256 and verify on read | [ADR-0020](../../../adr/0020-security-model.md) |
| Prefix trie with per-layer snapshots, special rules for recurrent/sliding layers (MLX runner) | Input for the hybrid-model work after v1, next to our hash-chain prefix index | ADR-0016, D14 |
| Validate everything from a registry (Probllama) | Strict, fuzzed parsers; never trust a digest or path from a manifest | D15, ADR-0020 |

**Do differently**
| Ollama | ULIE | Why / decision |
|---|---|---|
| Wraps an engine; memory known by parsing child logs | Own engine; memory known from our own allocator, exposed as metrics | ADR-0016, ADR-0019 |
| 1 request per model by default; KV = ctx × slots, reserved up front | Paged KV shared by all sequences; concurrency limited by blocks, not slots | ADR-0016, ADR-0017 |
| Many models per server, idle unload, reload on option change | One model per server (NG-18); scale with replicas | PRD NG-18, [ADR-0014](../../../adr/0014-deployment-and-hosting.md) |
| Env-var-only config | Flags + env + YAML, unknown keys are errors | D18, [ADR-0013](../../../adr/0013-configuration-flags-env-yaml.md) |
| No auth, no `/metrics`, `/` as health | Bearer keys, `/metrics`, `/health` + `/ready` | D16, ADR-0019, ADR-0020 |
| Native NDJSON API first, OpenAI second | OpenAI HTTP + SSE only | D16, [ADR-0011](../../../adr/0011-openai-compatible-http-api.md) |
| Two template systems (Go templates + Jinja) and per-model Go parsers | One C++ Jinja engine with limits; small `ToolParser` per family | stack section 2 |
| Engine swapped three times; glue and patch layer | Keep our own core stable; isolate third-party parts behind interfaces | D9, [ADR-0005](../../../adr/0005-backend-abstraction.md) |

**Open question:** should `ulie` accept Ollama-style names (`qwen3:0.6b`) as a convenience that
maps to a local GGUF blob? Cheap UX win, but adds a registry format we do not control. Unverified
value; park until after v1.

## 10. Hands-on study plan

Goal: see the manager/engine split with your own eyes, and measure what the wrapper costs.
About 3 hours. Works on the local 6-core CPU; step 5 needs the Kaggle T4.

**Step 1: install and run (CPU, local, ~20 min).** The installer needs sudo; the tarball
can go in your home folder instead.
```bash
mkdir -p ~/opt/ollama && cd ~/opt/ollama
curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst | tar --zstd -x
export PATH=$HOME/opt/ollama/bin:$PATH OLLAMA_MODELS=$HOME/.ollama/models
OLLAMA_DEBUG=1 ollama serve > ~/ollama.log 2>&1 &
ollama pull qwen3:0.6b          # tag existed in 2025; pick another small tag if gone
ollama run qwen3:0.6b "Explain KV cache in one line." --verbose   # prints tok/s
ollama ps                        # SIZE, PROCESSOR, CONTEXT, UNTIL
```

**Step 2: find the child process and its flags (~15 min).**
```bash
ps -eo pid,args | grep -E 'llama-server|ollama runner' | grep -v grep
grep -E 'starting llama-server|offloaded|buffer size|default_num_ctx' ~/ollama.log | head -20
```
Write down: the `-c` and `-np` values, the port, the KV buffer size. Check `-c = num_ctx × np`.

**Step 3: the registry on disk (~15 min).**
```bash
find $OLLAMA_MODELS/manifests -type f | head
cat "$(find $OLLAMA_MODELS/manifests -type f | head -1)" | python3 -m json.tool
ollama show qwen3:0.6b --modelfile | head -20     # FROM line = GGUF blob path
ls -la $OLLAMA_MODELS/blobs | head
```
Match each layer's `mediaType` to section 4.4. Hash one blob with `sha256sum` and compare.

**Step 4: concurrency vs slots (CPU, ~40 min).** Restart with 1 then 4 slots and send 8
requests at once.
```bash
cat > /tmp/conc.sh <<'EOF'
seq 8 | xargs -P 8 -I{} curl -s localhost:11434/api/generate \
 -d '{"model":"qwen3:0.6b","prompt":"Count to 50.","stream":false,"options":{"num_predict":128}}' \
 | python3 -c 'import sys,json;[print(json.loads(l)["eval_count"],json.loads(l)["total_duration"]/1e9) for l in sys.stdin]'
EOF
pkill -f 'ollama serve'; OLLAMA_NUM_PARALLEL=1 ollama serve >~/o1.log 2>&1 & sleep 3; time bash /tmp/conc.sh
pkill -f 'ollama serve'; OLLAMA_NUM_PARALLEL=4 ollama serve >~/o4.log 2>&1 & sleep 3; time bash /tmp/conc.sh
```
Record wall time and per-request durations in a table. Expect queueing with 1 slot.

**Step 5: wrapper overhead on the T4 (Kaggle, ~60 min).** In a Kaggle notebook with GPU T4:
```bash
!curl -fsSL https://ollama.com/install.sh | sh        # Kaggle runs as root
!nohup ollama serve > /kaggle/working/ollama.log 2>&1 &
!sleep 5 && ollama pull qwen3:0.6b && ollama run qwen3:0.6b "hi" --verbose && ollama ps
!grep -E 'CUDA0|offloaded|default_num_ctx' /kaggle/working/ollama.log | head
```
Then run the **same GGUF blob** with plain llama.cpp (`llama-bench -m <blob> -p 512 -n 128`, build
steps in [llama-cpp.md](llama-cpp.md) section 10) and compare decode tok/s with Ollama's
`eval_count / eval_duration`. Any gap is the wrapper's cost. Note T4 has 15 GiB, so Ollama will
default to 4k context.

**Step 6: read the code (~30 min).** In this order: `llm/server.go` (interface), `startLlamaServer`
and `PredictServerVRAM` in `llm/llama_server.go`, `processPending` and `load` in `server/sched.go`.
Answer: where would ULIE's estimator (ADR-0016) sit if it replaced log parsing?

## 11. Quiz

1. Since v0.30, what actually runs the matrix math for a GGUF model in Ollama?
<details><summary>Answer</summary>An upstream llama.cpp <code>llama-server</code> child process (pinned build, b12651 today), started by Ollama's Go server on a random localhost port. Ollama's own Go GGML engine is gone; only the MLX runner is still Ollama's own engine code.</details>

2. You set `num_ctx` 8192 and `OLLAMA_NUM_PARALLEL=4`. What context does llama-server get, and why does that matter?
<details><summary>Answer</summary><code>-c 32768</code> (8192 × 4) with <code>-np 4</code>. The KV cache is reserved for all four slots up front, so memory grows linearly with parallelism. A paged KV cache shares blocks instead.</details>

3. How does Ollama learn how much VRAM a loaded model really uses?
<details><summary>Answer</summary>A coarse formula (file size + f16 KV) guides placement; llama-server does the real fit; then Ollama parses llama-server's log lines ("CUDA0 KV buffer size = … MiB", "offloaded N/M layers") with regexes. Brittle across llama.cpp updates.</details>

4. What does Ollama do if loading a model fails with out-of-memory?
<details><summary>Answer</summary>It retries once: it lowers an automatic <code>num_ctx</code> one tier or evicts the other loaded models, then loads again (<code>oomRetryAttempted</code>). A second failure goes back to the client.</details>

5. Why did Ollama peak at 41 tok/s against vLLM's 793 in Red Hat's A100 test, and does that apply to v0.40?
<details><summary>Answer</summary>Fixed per-request slots (4 default, 32 tuned), no paged KV and a different scheduler, so throughput stayed flat with users. The test used Ollama 0.9.2 (old engine), so v0.40 numbers will differ; the slot model is similar via llama-server, but it must be re-measured.</details>

6. Name two Ollama ideas ULIE should copy and one it should not.
<details><summary>Answer</summary>Copy: an <code>ollama ps</code>-style "where did the model go" report, and the memory-based default context with one OOM retry (also: child-process isolation, content-addressed blobs). Do not copy: many models per server with idle unload (PRD NG-18), or log-scraping for memory, or no auth/metrics.</details>

## 12. Sources
All checked 2026-11-26.
1. Ollama repository and source @784dd54: https://github.com/ollama/ollama/tree/784dd544291825e8f5f064672dc2bd7f4d9345ed (files linked inline: `llm/server.go`, `llm/llama_server.go`, `server/sched.go`, `server/routes.go`, `server/download.go`, `manifest/`, `envconfig/config.go`, `mlxrunner/`, `llama/README.md`, `llama/compat/README.md`, `docs/*.mdx`)
2. Ollama releases (v0.40.18 and earlier; v0.3.13, v0.40.4, v0.40.7 notes): https://github.com/ollama/ollama/releases and https://github.com/ollama/ollama/releases?q=llama-server&expanded=true
3. Ollama v0.30.0 release: https://github.com/ollama/ollama/releases/tag/v0.30.0
4. Ollama blog, "Improved performance and model support with GGUF" (5 Jun 2026): https://ollama.com/blog/gguf (vendor)
5. Ollama blog, "Ollama's new engine for multimodal models" (15 May 2025): https://ollama.com/blog/multimodal-models (vendor)
6. Ollama blog index (MLX, scheduling, cloud posts): https://ollama.com/blog (vendor)
7. Ollama docs: FAQ https://docs.ollama.com/faq, GPU https://docs.ollama.com/gpu, context length https://docs.ollama.com/context-length, Modelfile https://docs.ollama.com/modelfile, import https://docs.ollama.com/import, Linux https://docs.ollama.com/linux, Docker https://docs.ollama.com/docker (read from `docs/` in the repo @784dd54; site URLs assumed to mirror them)
8. Red Hat Developers, "Ollama vs. vLLM: A deep dive into performance benchmarking" (8 Aug 2025): https://developers.redhat.com/articles/2025/08/08/ollama-vs-vllm-deep-dive-performance-benchmarking
9. Wiz Research, "Probllama" CVE-2024-37032: https://www.wiz.io/blog/probllama-ollama-vulnerability-cve-2024-37032
10. Cisco, "Detecting exposed LLM servers: Shodan case study on Ollama": https://blogs.cisco.com/security/detecting-exposed-llm-servers-shodan-case-study-on-ollama
11. The Hacker News, "Researchers find 175,000 publicly exposed Ollama servers" (Jan 2026): https://thehackernews.com/2026/01/researchers-find-175000-publicly.html (secondary, reports SentinelLABS/Censys)
12. Sibling notes: [llama-cpp.md](llama-cpp.md), [vllm.md](vllm.md), [../../domains/reliability.md](../../domains/reliability.md)
