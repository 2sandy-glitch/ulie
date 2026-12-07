> **Superseded on 2026-11-30 by [design/README.md](../design/README.md) (architecture v2, decisions D23-D33).** Kept as history; do not update.

# ULIE architecture v1.0

## 1. Status

| Field | Value |
|---|---|
| Version | v1.0 |
| Date | 2026-11-24; updated 2026-11-26/27 for the ADR-0016/0017 amendments (D22) |
| Status | Accepted, pending owner review (same status as D8-D21 and ADR-0001 to ADR-0022) |
| Built from | [research/recommended-stack.md](../research/recommended-stack.md) (main input), [research/feasibility.md](../research/feasibility.md), the domain and engine notes in [research/](../research/README.md), the ADRs in [adr/](../adr/README.md), and [decisions.md](../decisions.md) D1-D22 |
| Replaces | The pre-research draft of 23 Nov 2026 (wholly rewritten). The old `requirements.md`, `platform-support.md`, `roadmap.md` and PRD drafts are not evidence for anything here |
| Scope | The whole engine for v1.0: what each part does, what we reuse or build, how a request flows, threads and processes, source layout, support tiers |
| How it changes | A design change needs a new ADR first (see [adr/README.md](../adr/README.md)); then this file is updated to match |

**Milestone labels** follow the ADRs: Phase 0b (spikes), Phase 1 (basic runtime, includes v0.1),
Phase 2 (performance engine), Phase 3 (production serving), Phase 4 (breadth, v1.0), Phase 5
(advanced, after v1) ([feasibility](../research/feasibility.md) section 7). Mapping to M1-M5:
[PRD 4.7](../prd/scope-and-phases.md#adr-and-architecture-phase-labels).

**How to read this file.** Read sections 2, 3 and 5 first: they give the whole picture in a few
minutes. Sections 4 and 6 hold the detail. Every technical word is in the glossary (section 10).

## 2. The whole engine in 10 lines

1. A program sends a chat request to ULIE over HTTP, in the same format OpenAI uses.
2. The **serving** layer checks the API key and the request limits, fills in the model's chat
   template, and turns the text into numbers (tokens).
3. It hands the tokens to the engine through one narrow door, the `EngineChannel`. If the queue
   is full, it answers "busy, try again" (HTTP 503) instead of falling over.
4. One **engine thread** runs a loop. Each turn of the loop is a *step*.
5. In each step the **scheduler** picks which requests run and how many tokens each gets, within
   a fixed token budget. New requests join as soon as there is room (continuous batching).
6. The **KV cache manager** gives each request numbered memory blocks to store what the model has
   already read, and lets requests with the same opening text share blocks (prefix cache).
7. The **model runner** runs the model's layers. Each maths operation is looked up in the **ops
   registry**, which picks our own kernel, a vendor library, or the CPU version, once, at load.
8. The **backend** layer (CPU, NVIDIA CUDA, AMD HIP) owns the device memory and streams; nothing
   above it touches vendor code.
9. The **sampler** picks the next token; the serving layer turns tokens back into text and
   streams each piece to the client as it is made (Server-Sent Events).
10. Around all of this: metrics, logs, security checks, config and model management. If the GPU
    hits an error it cannot recover from, the process stops cleanly and is restarted.

## 3. The picture

![ULIE architecture v1.0](../images/ulie-architecture-v1.png)

*Figure 1. ULIE v1.0: four layers from the brief (Client/API, Serving, Runtime and scheduler,
Backend abstraction) above the hardware, with the KV cache, models and ops registry inside the
runtime, and the cross-cutting services on the side.*

Scalable version: [images/ulie-architecture-v1.svg](../images/ulie-architecture-v1.svg).

The brief's key rule holds throughout: **serving, runtime and hardware backend are separate**
([brief](../research/brief.md) section 1). Each layer talks only to the one below it, through a
small interface.

Figure 1 draws six bands so each one stays small. They map to the brief's four layers like this:

| Layer (brief) | Band(s) in Figure 1 | Sections here | Talks to the layer below through |
|---|---|---|---|
| Client / API | 1. Clients, plus the HTTP/SSE server and OpenAI endpoints in band 2 | 4.1 | HTTP + JSON + SSE |
| Serving | 2. API & Serving | 4.2 | `EngineChannel` (token in, token stream out) |
| Runtime / scheduler | 3. Runtime (scheduler, KV cache, models, tokenizer) | 4.3, 4.4, 4.5 | `StepPlan` to an `Executor`; ops registry |
| Backend abstraction | 4. Ops registry and 5. Backends | 4.6, 4.7 | `Device` / `Buffer` / `Stream` / `Event` |
| (Hardware) | 6. Hardware | 4.7, 9 | Vendor drivers and runtimes |
| Cross-cutting | Right-hand column | 4.8 | Used by every layer |

The tokenizer sits in the runtime band because it belongs to the model (section 4.5), but the
serving layer is the part that calls it (section 4.2).

## 4. The layers

Column key for every "Parts" table. **Reuse:** use an existing library as is. **Abstract:** our
own interface, with one or more implementations behind it. **Build:** we write it. **Defer:**
later phase. **Skip:** not planned. A part marked "v1.x" or a later phase is designed for now and
built later.

### 4.1 Client and API layer

**What it does.** Gives every client one public way in: OpenAI-compatible HTTP/1.1 with JSON
bodies and Server-Sent Events (SSE) for streaming. Any OpenAI client works by changing its
`base_url` ([api-and-serving](../research/domains/api-and-serving.md) F3, [ADR-0011](../adr/0011-openai-compatible-http-api.md)).

**Everyday analogy.** A standard menu and order form. Every customer already knows how to fill
it in, so we do not print our own form (no ULIE SDK).

**Parts**

| Part | Job | Reuse/abstract/build | Tool/library | ADR |
|---|---|---|---|---|
| Transport | HTTP/1.1 + JSON + SSE; nothing else public | Build (on reused libs) | cpp-httplib, nlohmann::json | [0011](../adr/0011-openai-compatible-http-api.md) |
| Endpoints (v1) | `/v1/chat/completions`, `/v1/completions` (with logprobs, needed by lm-eval), `/v1/models`, `/health`, `/ready`, `/metrics` | Build | Own C++ | [0011](../adr/0011-openai-compatible-http-api.md) |
| Request schema + SSE writer | C++ structs; usage chunk; `max_completion_tokens`; array-form content; `data: [DONE]` | Build | Own C++ | [0011](../adr/0011-openai-compatible-http-api.md) |
| Client SDK | The official `openai` SDK, pinned in CI tests | Skip (no own SDK) | `openai` (Python) | [0011](../adr/0011-openai-compatible-http-api.md) |
| Reasoning output | Streaming `<think>` splitter that fills `reasoning_content` | Build | Own C++ | [0009](../adr/0009-model-architecture-registry-and-scope.md) |
| Structured outputs (v1.x) | Grammar-constrained decoding | Abstract (`GrammarBackend`) | XGrammar first, llguidance second | None yet ([stack](../research/recommended-stack.md) section 1) |
| Tool calling (v1.x) | Parse tool calls per model family | Build (`ToolParser`) | Own, Qwen/Hermes style first | None yet ([stack](../research/recommended-stack.md) section 1) |
| Responses API (v1.x) | Stateless subset | Defer | Own | None yet |
| gRPC | Internal protocol only, if processes split | Defer | - | [0011](../adr/0011-openai-compatible-http-api.md), [0012](../adr/0012-staged-process-model.md) |
| WebSocket | - | Skip | - | [0011](../adr/0011-openai-compatible-http-api.md) |

**What we build ourselves.** The request structs, the SSE writer, the endpoint handlers and the
`<think>` splitter. They are small, must be byte-compatible with what clients parse, and are a
good learning surface ([api-and-serving](../research/domains/api-and-serving.md)).

### 4.2 Serving layer

**What it does.** Turns an HTTP request into an engine request and the engine's tokens back into
an HTTP stream. On the way in it guards the engine: key check, input limits, chat template,
tokenizing, admission. On the way out it detokenizes, applies stop strings, and handles client
disconnects ([stack](../research/recommended-stack.md) section 2).

**Everyday analogy.** The front desk of a restaurant. It checks the booking (API key), refuses
silly orders (limits), writes the order as a kitchen ticket (template + tokens), says "full, come
back in a minute" when the kitchen is overloaded (503 + Retry-After), and carries each dish out
as soon as it is ready (streaming).

**Parts**

| Part | Job | Reuse/abstract/build | Tool/library | ADR |
|---|---|---|---|---|
| `HttpServer` | Accept connections; one thread per open connection | Reuse, behind our interface | cpp-httplib (MIT, header-only) | [0011](../adr/0011-openai-compatible-http-api.md) |
| Auth | Static bearer keys from env or file; constant-time compare; all routes except `/health` and `/ready`; separate admin key | Build | Own C++ | [0020](../adr/0020-security-model.md) |
| Input limits | Caps on body size, tokens, `n`, `top_logprobs` (max 20), stop strings, token-id range, wall time, slow clients; invalid input gives 4xx | Build | Own C++ | [0020](../adr/0020-security-model.md) |
| Chat templates | Render the model's template; step, output and time limits; request-supplied templates off | Reuse | C++ Jinja subset (llama.cpp `common/jinja` or minja, after licence review) | [0020](../adr/0020-security-model.md) |
| Tokenize / detokenize | Call the `Tokenizer` (section 4.5) | Abstract | HF tokenizers via shim | [0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md) |
| Streaming detokenizer + stop strings | Turn token ids into text pieces; hold back text that might be the start of a stop string | Build | Own C++ | [0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md) |
| Admission + backpressure | Bounded queue by request count and queued tokens; 503 + Retry-After when full; 429 only for per-key rate limits | Build | Own C++ | [0017](../adr/0017-token-budget-step-scheduler.md) |
| Engine request API | Versioned token-in / token-stream-out API: submit, stream, cancel, stats; small C ABI | Build | Own C/C++ | [0003](../adr/0003-language-cpp-core-and-server.md) |
| `EngineChannel` | The only path between serving and runtime; messages, no shared state; in-process queue first, IPC in worker mode | Abstract | Own C++ | [0012](../adr/0012-staged-process-model.md) |
| Cancellation | On client disconnect or write failure, send cancel; engine frees blocks at the next step boundary | Build | Own C++ | [0017](../adr/0017-token-budget-step-scheduler.md) |
| Health, ready, drain | `/health` = process alive; `/ready` = model loaded, not draining; on SIGTERM stop accepting and drain (default 25 s) | Build | Own C++ | [0012](../adr/0012-staged-process-model.md) ([reliability](../research/domains/reliability.md)) |
| TLS, quotas, multi-replica routing | Done in front of ULIE | Reuse | Reverse proxy / ingress | [0020](../adr/0020-security-model.md) |

**What we build ourselves.** Auth, limits, admission, cancellation, the streaming detokenizer with
stop-string hold-back, health/ready/drain, the engine request API and the in-process
`EngineChannel`. We reuse the HTTP parser, JSON and the Jinja engine. Watch item: cpp-httplib is
blocking, one thread per connection (cpp-httplib v0.67.0: base max(8, cores-1), up to 4x base; 15-60 threads on the 8-core/16-thread laptop), so load tests
at 1/10/50/100 streams decide whether we swap it ([ADR-0011](../adr/0011-openai-compatible-http-api.md)).

### 4.3 Runtime and scheduler

**What it does.** Runs the engine loop on one thread. Every step it decides which requests run
and how many tokens each processes, under one token budget. It sends that decision (a `StepPlan`)
to the executor, which runs the model and samples the next tokens
([scheduling-and-batching](../research/domains/scheduling-and-batching.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md)).

**Everyday analogy.** A restaurant host seating guests as tables free up. The host does not wait
for a whole group of new guests before starting; as soon as one table empties, the next guest
sits down (continuous batching). The kitchen can cook only so many plates per round (the token
budget). A guest with a huge order gets it in courses so others are not kept waiting (chunked
prefill). If the room is over-full, the last guest seated is asked to wait outside and starts
again later (recompute preemption).

**Parts**

| Part | Job | Reuse/abstract/build | Tool/library | ADR |
|---|---|---|---|---|
| Engine thread + loop | Owns all scheduler and KV state; no locks; loop = take messages, schedule, execute, emit tokens | Build | Own C++ | [0017](../adr/0017-token-budget-step-scheduler.md) |
| Step scheduler | `{request: num_tokens}` per step under one token budget; running first, then waiting; decode-first with a long-prefill cap; chunked prefill falls out of the budget | Build (port of vLLM V1 design, credited) | Own C++ | [0017](../adr/0017-token-budget-step-scheduler.md) |
| `Policy` | Waiting-queue order + preemption victim; FCFS first, priority with aging later | Abstract | Own C++ | [0017](../adr/0017-token-budget-step-scheduler.md) |
| Preemption | Recompute only, all-or-nothing; "no-evict" admission mode, default on the CPU backend; no swap | Build | Own C++ | [0017](../adr/0017-token-budget-step-scheduler.md) |
| Multi-token steps | A request may get k tokens per step (prompt chunk, 1, or draft length) with rollback, so speculative decoding fits later | Abstract | Own C++ | [0017](../adr/0017-token-budget-step-scheduler.md) |
| `StepPlan` + `Executor` | Serialisable plan handed to an executor; `LocalExecutor` in v1; multi-GPU executor later | Abstract | Own C++ | [0017](../adr/0017-token-budget-step-scheduler.md) ([distributed](../research/domains/distributed-inference.md)) |
| Model runner | Persistent batch: a fixed state row per request, one flat token batch, inputs prepared on the device, no device sync inside the loop | Build | Own C++ | None yet ([vllm](../research/engines/vllm.md)) |
| Sampler | Greedy, temperature, top-k, top-p, min-p, penalties; logprobs | Build (kernels in 4.6) | Own | [0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| Fake runner + trace replay | Test the scheduler on CPU with no model | Build | GoogleTest | [0021](../adr/0021-testing-and-benchmarking-approach.md) |
| Watchdog | Step heartbeat; soft timeout dumps state, hard timeout treated as a crash | Build | Own C++ | None yet ([reliability](../research/domains/reliability.md)) |
| CUDA/HIP graphs (end of Phase 2) | Capture decode per batch-size bucket | Defer | CUDA / HIP graph APIs | None yet ([quantization-and-optimization](../research/domains/quantization-and-optimization.md)) |
| Sequence groups (`n` > 1, beam search) | The `n` sequences of one request are scheduled, preempted and cancelled together; beam search re-ranks them each step | Build | Own C++ | [0017](../adr/0017-token-budget-step-scheduler.md) (FR-S19 Must M3; FR-S20 Should M4) |
| Overlap scheduling | Prepare step n+1 while step n runs | Build at M4 (Should, FR-S21), after a host-time profile; `--no-overlap` kept | Own C++ | [0017](../adr/0017-token-budget-step-scheduler.md) |
| Speculative decoding (Phase 5) | n-gram first, EAGLE later | Defer | - | [0017](../adr/0017-token-budget-step-scheduler.md) |
| Disaggregated prefill/decode | Only a KV export/import hook | Skip in v1 | - | None ([scheduling-and-batching](../research/domains/scheduling-and-batching.md)) |

**What we build ourselves.** All of it. No reusable C++ scheduler library exists outside full
engines; it is pure CPU logic, testable on the laptop, and it is the core technique of modern
engines ([stack](../research/recommended-stack.md), "What we build ourselves").

### 4.4 KV cache and memory

**What it does.** Stores the keys and values (the "KV cache") that each attention layer has
already computed, so each new token only needs its own work. The memory is split into
fixed-size blocks; each request holds a list of block numbers (its block table). Requests that
start with the same text can share blocks (prefix cache). All device memory is allocated once at
start-up ([memory-and-kv-cache](../research/domains/memory-and-kv-cache.md), [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md)).

**Everyday analogy.**
- **KV cache** = a notebook of what was already read. Without it, the model would re-read the
  whole conversation for every new word.
- **Paged KV** = a parking lot with numbered bays. A long request parks in bays 7, 21 and 40; they
  need not be next to each other. Its ticket (block table) lists the bays. No space is kept empty
  "just in case", so waste drops from 60-80% to under 4%.
- **Prefix cache** = two cars sharing the same bays for the same first part of the journey. A
  counter on each bay (ref count) says how many tickets use it; a bay is reusable only when the
  counter is zero.

**Parts**

| Part | Job | Reuse/abstract/build | Tool/library | ADR |
|---|---|---|---|---|
| Block pool | Paged pool: block tables, ref counts, LRU free list; one allocation at start-up. Copy-on-write fork: a child block table shares the parent's blocks (ref count +1); a write into a shared block copies it first (FR-K19, M3) | Build | Own C++ | [0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| Block size | Setting; start at 16; choose 16/32/64 by benchmark | Build | - | [0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| Page-table format | CSR int32 (`indptr`, `indices`, `last_page_len`), so own kernels and FlashInfer read the same tables | Abstract | Own | [0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| `PrefixIndex` | Hash chain per full block, tenant salt in the first block, token compare on every hit (a collision is a miss, never wrong output); RadixTreeIndex (FR-K20, Should, M4) as the second implementation; the hash chain stays the default until the radix index measures equal or better | Abstract | Own C++ | [0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| Eviction | LRU over blocks with ref count 0 | Build | Own C++ | [0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| Per-layer cache spec | Each layer declares PagedKV, SlidingKV, Latent (MLA) or State (linear attention / Mamba); v1 builds PagedKV and SlidingKV | Abstract | Own C++ | [0009](../adr/0009-model-architecture-registry-and-scope.md), [0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| Device memory arena | One KV allocation + workspace arena; no device malloc on the per-token path (`cudaFree` syncs the device) | Build | Own C++ over `Device` | [0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| Memory estimator + admission | KV formula + a profiled worst-case forward; reject requests that can never fit | Build | Own C++ | [0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| KV quantization | int8 per-token-head first (works on T4); FP8 E4M3 on sm89+ (L4) as Should | Build | Own kernels | None yet ([stack](../research/recommended-stack.md) section 4) |
| CPU offload tier (Phase 5) | Pinned-host second tier for small GPUs | Defer | Own | None yet |
| Lossy eviction, virtual-memory KV | - | Skip | - | None ([memory-and-kv-cache](../research/domains/memory-and-kv-cache.md)) |

**What we build ourselves.** The whole manager: pool, block tables, ref counts, prefix index,
eviction, estimator. No reusable C++ KV manager exists. It is the most valuable thing to learn
and show, and it is checked by a block-accounting invariant (free + used = total) and cache on/off
A/B tests ([ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md)).

### 4.5 Models: registry, weight sources, tokenizer

**What it does.** Knows how to build each supported model. The **registry** maps the
architecture string in `config.json` (for example `Qwen3ForCausalLM`) to a recipe: config
normaliser, weight-name map, layer builder, RoPE layout. A **`WeightSource`** reads a model file
(safetensors or GGUF) and hands out named tensors; backends never parse files. The **tokenizer**
turns text into token ids and back, exactly as the model was trained
([model-architectures](../research/domains/model-architectures.md), [model-formats-and-loading](../research/domains/model-formats-and-loading.md)).

**Everyday analogy.**
- **Registry** = the index of a recipe book. Many dish names (Qwen3, Llama 3, Mistral) point to
  the same base recipe with small switches.
- **`WeightSource`** = the delivery service. The kitchen gets the same named ingredients whether
  they came in a safetensors box or a GGUF crate, and the delivery checks every box before it is
  opened (strict, fuzzed readers).
- **Tokenizer** = a translator from words to numbered tickets. One wrong number is a silent
  mistake, so we use the reference translator.

**Parts**

| Part | Job | Reuse/abstract/build | Tool/library | ADR |
|---|---|---|---|---|
| Architecture registry | Arch string to {config normaliser, weight-name map, layer builder, RoPE layout, options}; many strings share one builder | Build | Own C++ | [0009](../adr/0009-model-architecture-registry-and-scope.md) |
| Config normaliser | Reads `config.json`; handles `rope_scaling`/`rope_parameters`, `layer_types`, `text_config`; refuses unknown keys that change the maths | Build | nlohmann::json | [0009](../adr/0009-model-architecture-registry-and-scope.md) |
| Layer blocks | RMSNorm/LayerNorm, QK-norm, RoPE (default, linear, llama3, yarn, partial), gated MLP, MoE router | Build | Own C++ over ops registry | [0009](../adr/0009-model-architecture-registry-and-scope.md) |
| `WeightSource` | Named tensors from any format; mmap views | Abstract | Own C++ | [0010](../adr/0010-model-formats-safetensors-then-gguf.md) |
| Safetensors reader (Must, v0.1) | Strict: 100 MB header cap, checked arithmetic, no holes or overlaps, dtype allow-list, sharded index; fuzzed | Build | Own C++ + libFuzzer | [0010](../adr/0010-model-formats-safetensors-then-gguf.md) |
| GGUF reader (Should, v1.0) | v3; F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K; ggml used as test oracle; fuzzed | Build | Own C++ | [0010](../adr/0010-model-formats-safetensors-then-gguf.md) |
| Pickle checkpoints | Refused with a clear error; offline converter in `tools/` | Skip | `tools/convert_to_safetensors.py` | [0010](../adr/0010-model-formats-safetensors-then-gguf.md) |
| `Tokenizer` | encode / decode / vocab | Reuse, behind our interface | HF Rust crate `tokenizers = "=0.23.2"` (crates.io latest stable, 2026-09-03; 0.23.3 was Python-only) via own Rust `extern "C"` shim; `tokenizers-cpp` fallback | [0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md) |
| Own GPT-2 BPE | Optional learning milestone; never the default | Build (Could) | Own C++ | [0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md) |
| Download + cache | `hf download`; engine resolves `repo@commit` in the HF cache; SHA-256 vs Hub LFS hash | Reuse + build | `hf` CLI; own check | [0020](../adr/0020-security-model.md) |
| Correctness oracle | Reference logits from HF transformers (in `tools/` only); tiny random-weight models in CI | Reuse | transformers | [0021](../adr/0021-testing-and-benchmarking-approach.md) |

Model scope ([ADR-0009](../adr/0009-model-architecture-registry-and-scope.md)): Llama-layout dense
models are Must (Qwen3-0.6B first at v0.1, then Qwen2.5, Llama 3, Mistral); sliding window and MoE
are Should for v1.0; hybrid linear attention is the first target after v1; T5 and pure Mamba are
Won't.

**What we build ourselves.** The registry, config normaliser, layer blocks and both file readers.
The readers are small specs but security-relevant, so they must be strict and fuzzed. We reuse
the tokenizer: Unicode normalisation and regex pre-tokenizers are large, and llama.cpp needed
about 17,600 lines for its version ([model-formats-and-loading](../research/domains/model-formats-and-loading.md)).

### 4.6 Kernels and ops registry

**What it does.** Does the maths. Every operation (op) the model needs, such as RMSNorm, matrix
multiply or attention, goes through one **ops registry**: op x dtype x device capability to an
implementation. Each op has a CPU reference, most have our own GPU kernel, and some have a vendor
library version. The choice is made once at model load. An op with no implementation fails at
load with a clear error, never silently ([ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md),
[ADR-0005](../adr/0005-backend-abstraction.md)).

**Everyday analogy.** A staffing list. For each job (op), skill level (dtype) and site (device)
it names who can do it: our own worker, a specialist firm (vendor library), or the trainee who
does it slowly but always right (CPU reference). The list is read once when the shift is planned,
not before every dish.

**The split ("split hybrid", D10).** Reuse what is compute-bound and heavily tuned (GEMM, prefill
attention). Build what is memory-bound, serving-specific and small (norms, RoPE, activations, KV
writes, sampling, paged decode attention). Memory-bound kernels have a clear target: the
bandwidth roofline ([inference-fundamentals](../research/domains/inference-fundamentals.md)).

**Parts**

| Part | Job | Reuse/abstract/build | Tool/library | ADR |
|---|---|---|---|---|
| Ops registry | op x dtype x capability to {own, library, CPU ref}; `supports()` check; fixed after load | Abstract | Own C++ | [0005](../adr/0005-backend-abstraction.md) |
| Dense GEMM | Matrix multiply | Reuse | cuBLAS(Lt), hipBLAS(Lt), oneDNN/OpenBLAS (x86), KleidiAI (ARM, later) | [0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| Memory-bound ops | RMSNorm, RoPE, SiLU-mul, residual, embedding, KV write; fused where measured | Build | Own CUDA C++ (HIP-built); own AVX2/NEON C++ | [0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| Sampling | Greedy, temperature, top-k/p, min-p, penalties | Build | Own; FlashInfer sampler only as a comparison | [0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| Paged decode attention | Attention for one new token over paged KV | Build (+ reuse) | Own kernel; FlashInfer fast path if spike S1 passes | [0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| Prefill attention | Attention over a prompt chunk | Abstract | FlashInfer default if S1 passes; own simple fallback; own FlashAttention-style kernel as Should learning milestone; CK/aiter on AMD later | [0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| KV int8 quant/dequant | Fused into KV write and attention | Build | Own | [0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| GGUF dequant + GEMV | Q8_0, Q4_K, Q5_K, Q6_K; CPU first, checked against ggml | Build | Own | [0004](../adr/0004-kernel-strategy-split-hybrid.md), [0010](../adr/0010-model-formats-safetensors-then-gguf.md) |
| INT4 weight-only GEMM | GPTQ/AWQ on NVIDIA | Reuse | Marlin-style kernel (Apache-2.0) + own dequant-GEMV for batch 1 | [0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| MoE expert compute | Naive gather/scatter first; grouped GEMM later behind the same op | Abstract | Own, then library | None yet ([stack](../research/recommended-stack.md) section 6) |
| GPU portability header | One thin `gpu_*` wrapper so CUDA sources build with HIP | Build | Own header | [0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| Own GEMM (after v1) | Learning step, benchmarked against cuBLAS | Defer | - | [0004](../adr/0004-kernel-strategy-split-hybrid.md) |

Hardware facts that shape this layer ([stack](../research/recommended-stack.md) section 6):
FlashAttention-2 does not run on the T4 (Turing); FlashInfer lists sm75 but which kernels work
from C++ there is unverified (spike S1, Phase 0b); the T4 has no BF16 or FP8 compute, so T4 runs
use FP16.

**What we build ourselves.** The registry, the memory-bound kernels, sampling, paged decode
attention, KV-quant and GGUF kernels, and the CPU reference for every op. Each GPU kernel is
tested against its CPU twin over a shape grid and reports % of measured bandwidth roofline
([ADR-0021](../adr/0021-testing-and-benchmarking-approach.md)). If spike S1 fails, our simple
prefill kernel becomes the NVIDIA default and nothing else changes.

### 4.7 Backends and hardware

**What it does.** Hides each kind of hardware behind one small interface in two layers.
**Layer 1 (Device):** `Device`, `Buffer`, `Stream`, `Event`, copies, memory stats, last error.
**Layer 2:** the ops registry from 4.6. The backend also detects the hardware, checks driver and
architecture before loading a model, and refuses unsupported setups clearly
([hardware-and-accelerators](../research/domains/hardware-and-accelerators.md) F8, [ADR-0005](../adr/0005-backend-abstraction.md)).

**Everyday analogy.** A travel plug adapter. The engine has one plug shape; each country (CPU,
NVIDIA, AMD) gets an adapter. Before plugging in, we read the label on the socket (device
detection). If no adapter fits, we say so; we never jam the plug into the wrong socket (no silent
fallback).

**Parts**

| Part | Job | Reuse/abstract/build | Tool/library | ADR |
|---|---|---|---|---|
| Device layer | `Device`, `Buffer` (weights, KV, scratch, host-pinned), `Stream`, `Event`, async copy, `memory_stats()`, `last_error()`, `api_version` | Abstract | Own C++ | [0005](../adr/0005-backend-abstraction.md) |
| Device detection + `ulie info` | CPU ISA (CPUID/HWCAP), GPU arch, driver vs runtime, memory; checked before model load | Build | CUDA runtime + NVML, HIP + amd-smi | [0005](../adr/0005-backend-abstraction.md) |
| Fallback policy | Explicit `--device`; missing device or unsupported dtype fails at load unless `--allow-fallback` or `--dtype fp16`; a running model never moves to CPU | Build | Own C++ | [0005](../adr/0005-backend-abstraction.md) |
| CPU backend (x86) | AVX2 baseline + AVX-512 variant chosen at start-up; GEMM via oneDNN/OpenBLAS | Build + reuse | Own C++ | [0008](../adr/0008-platform-support-tiers.md) |
| CPU backend (ARM) | NEON path; KleidiAI later | Build + reuse | Own C++ | [0008](../adr/0008-platform-support-tiers.md) |
| CUDA backend | sm_75 (T4) to sm_90 + PTX; CUDA 13.x build, plus 12.x if Kaggle's driver is below 580 | Build | CUDA toolkit, cuBLAS | [0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| HIP backend | Same kernel sources built with HIP; compile-only ROCm CI early; MI300X (gfx942) runs at milestones | Abstract | ROCm, hipBLAS | [0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| `Communicator` + `ParallelConfig` | Seams for multi-GPU; v1 ships `NullCommunicator` (world size 1) and a thread version for a CPU TP=2 test | Abstract | NCCL / RCCL later | None yet ([distributed-inference](../research/domains/distributed-inference.md)) |
| Profiling markers | `ULIE_RANGE` / `ULIE_MARK` compile to NVTX v3, ROCTx, ITT or nothing | Abstract | Vendor marker libraries | [0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| Dynamic backend loading (.so/.dll) | Interface designed ABI-ready; loading added later | Defer (v1.x) | - | [0005](../adr/0005-backend-abstraction.md) |
| Whole-model `ModelBackend` | OpenVINO / QNN / TensorRT as a delegate kind | Skip in v1 | - | [0005](../adr/0005-backend-abstraction.md), [0008](../adr/0008-platform-support-tiers.md) |
| Intel GPU, Apple Metal, Vulkan, NPUs | Designed for, not built | Defer | - | [0008](../adr/0008-platform-support-tiers.md) |

**What we build ourselves.** The Device interface, device detection and `ulie info`, the
fallback policy, and the CPU, CUDA and HIP backends (thin wrappers over vendor runtimes plus our
kernels). We reuse vendor runtimes, BLAS libraries and, later, NCCL/RCCL. The brief's single
`execute()` class was replaced because it has no memory, streams or per-op checks
([ADR-0005](../adr/0005-backend-abstraction.md)).

### 4.8 Cross-cutting services

**What it does.** Services every layer uses: observability, security, reliability,
configuration and model management, plus build and test.

**Everyday analogy.** The services in a building: electricity meters (metrics), locks and ID
checks (security), smoke alarms and the fire exit (reliability), the thermostat (config) and the
goods-in log (model management). They run through every floor, not one room.

**Parts**

| Area | Part | Job | Reuse/abstract/build | Tool/library | ADR |
|---|---|---|---|---|---|
| Observability | Metrics registry | Atomic counters, gauges, fixed-bucket histograms, Prometheus text on `/metrics` | Build (behind `Metrics`) | Own; prometheus-cpp core as fallback | [0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| Observability | Names and labels | `ulie_` prefix + vLLM names; TTFT, TPOT; labels `model_name`, `backend`, `device`, `worker` | Reuse (conventions) | - | [0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| Observability | Engine memory accounting | Weights / KV / workspace / free bytes from `memory_stats()` | Build | Own | [0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| Observability | Logs | JSON lines; one finish line per request; no prompt text by default | Build | spdlog | [0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| Observability | Dashboards + device telemetry | Prometheus 3.x, Grafana, DCGM / AMD exporters | Reuse | Separate containers | [0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| Observability | OpenTelemetry tracing | Optional build flag after v1 (differs from the brief; owner to confirm) | Defer | opentelemetry-cpp | [0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| Security | Parser hardening | Strict readers; libFuzzer + ASan/UBSan; ClusterFuzzLite in CI | Build + reuse | libFuzzer | [0020](../adr/0020-security-model.md) |
| Security | Integrity | SHA-256 vs Hub LFS hash at a pinned revision | Build | Own | [0020](../adr/0020-security-model.md) |
| Security | Tenant salt | Tenant id mixed into prefix-cache hash; v1 documented single-tenant | Abstract | Own | [0020](../adr/0020-security-model.md) |
| Security | Secrets | Env vars or files only; never flags, never logged | Build | Own | [0013](../adr/0013-configuration-flags-env-yaml.md) |
| Security | Supply chain | Deps pinned by hash; Actions pinned by SHA; OSV-Scanner; SBOM; attestations | Reuse | Syft, OSV-Scanner | [0020](../adr/0020-security-model.md), [0018](../adr/0018-build-and-dependencies.md) |
| Reliability | Fail fast + restart | Sticky GPU error: clear log, non-zero exit, restarted by Docker/systemd/K8s | Build | Own | [0012](../adr/0012-staged-process-model.md) |
| Reliability | Worker mode (v1.0 Should) | Front + engine worker + supervisor; front keeps `/health`, 503 while worker restarts | Build | Own | [0012](../adr/0012-staged-process-model.md) |
| Reliability | No silent fallback | Device and dtype are explicit, logged and in metrics labels | Build | Own | [0005](../adr/0005-backend-abstraction.md) |
| Configuration | Flags + env + YAML | Same keys everywhere; CLI > env > file > defaults; unknown keys are errors; `version:` key | Build on reused libs | CLI11, yaml-cpp | [0013](../adr/0013-configuration-flags-env-yaml.md) |
| Model management | Model files + `/v1/models` | Files on disk pinned by commit; licence read and logged, not enforced | Build | Own | [0010](../adr/0010-model-formats-safetensors-then-gguf.md), [0022](../adr/0022-licence-and-dependency-licence-policy.md) |
| State | No database | Live state in memory; results in git; metrics in Prometheus | Skip | - | [0015](../adr/0015-no-database-in-v1.md) |
| Build | CMake + deps | CMake 4.x presets; FetchContent pinned by `URL_HASH`; Rust only for the tokenizer shim | Reuse | CMake, Cargo | [0018](../adr/0018-build-and-dependencies.md) |
| Test | Test + benchmark tools | Kernel-vs-CPU grids, HF golden logits, `ulie-bench`, pinned `vllm bench serve` | Build + reuse | GoogleTest, vLLM bench | [0021](../adr/0021-testing-and-benchmarking-approach.md) |
| Deploy | Artefacts | tar.gz/zip; CPU and CUDA Docker images (Phase 3); ROCm image (Phase 4); K8s example later | Build | Docker | [0014](../adr/0014-deployment-and-hosting.md) |
| Licence | Policy | Apache-2.0; GPL/AGPL deps blocked | Reuse | - | [0022](../adr/0022-licence-and-dependency-licence-policy.md) |

**What we build ourselves.** The metrics registry, memory accounting, request logs, limits, auth,
integrity check, fail-fast and worker-mode logic, and the config key table. Everything heavy or
standard is reused: Prometheus, Grafana, exporters, profilers, fuzzers, SBOM tools, the load
generator.

## 5. Life of a request

![Request flow](../images/ulie-request-flow-v1.png)

*Figure 2. One streaming chat request through ULIE v1.0 (single-process mode).*

Example: a client calls `POST /v1/chat/completions` with `"stream": true` on Qwen3-0.6B, on a T4.

The figure groups the work into 12 boxes; the table below splits it into 18 smaller steps. The
"Figure 2 box" column links each step to its box.

| Step | Figure 2 box | Where | What happens |
|---|---|---|---|
| 1 | 1 | Client | The official `openai` SDK sends the request to `base_url` with a bearer key. |
| 2 | 2 | Serving: `HttpServer` | A cpp-httplib thread takes the connection. It checks body size and the key (constant-time compare). No key: 401. |
| 3 | 2 | Serving: schema + limits | The JSON becomes a C++ request struct. Limits are checked (`max_tokens`, `n`, `top_logprobs`, stop strings). Bad input: 4xx, never a crash. |
| 4 | 3 | Serving: chat template | The model's Jinja template turns the messages into one prompt string, with step and time limits. |
| 5 | 3 | Models: `Tokenizer` | HF tokenizers (through the shim) turns the prompt into token ids. If the prompt can never fit in memory, the request gets a 400 now. |
| 6 | 4 | Serving: admission | The request goes into `EngineChannel`. If the bounded queue is full: 503 + Retry-After. Otherwise the thread waits on the request's token stream. |
| 7 | 5 | Runtime: scheduler | At the next step boundary the engine thread takes the request. Running requests are served first, then waiting ones, under the token budget. |
| 8 | 5 | KV cache | `PrefixIndex` looks for cached full blocks with the same opening tokens (same tenant); hits are token-compared and reused. Fresh blocks are taken from the pool for the rest. |
| 9 | 5 | Runtime: `StepPlan` | The scheduler writes the plan: this request gets a prompt chunk of N tokens this step (a long prompt is split over steps: chunked prefill). The plan goes to the `LocalExecutor`. |
| 10 | 6 | Runtime: model runner | The runner adds the request to its persistent batch, builds the flat token batch and the CSR block tables on the device. |
| 11 | 6, 7 | Kernels via ops registry | Per layer: RMSNorm (own), QKV GEMM (cuBLAS), RoPE (own), KV write into the paged blocks (own), attention (prefill: FlashInfer or own; decode: own paged kernel), MLP GEMMs (cuBLAS), SiLU-mul (own). Then the final logits. |
| 12 | 8 | Kernels: sampler | The sampler kernel picks the next token (greedy or temperature/top-k/top-p). Only token ids (and logprobs if asked) are copied back to the host. |
| 13 | 9 | Runtime: emit | When the prompt is done, the first token is pushed to the request's stream (time to first token, TTFT, is recorded). |
| 14 | 10, 11 | Serving: detokenize + SSE | The HTTP thread turns the id into text, holds back text that could start a stop string, and writes an SSE `data:` chunk. |
| 15 | 7-9 (loop) | Runtime: decode steps | Each later step gives this request 1 token, batched with all other running requests. New requests join whenever there is room (continuous batching). If blocks run out, the last admitted request is preempted and recomputed later. |
| 16 | 11, 12 | Finish | On end-of-sequence, a stop string or `max_tokens`, the engine sends the finish reason. The server writes the usage chunk and `data: [DONE]`. Blocks are released; full blocks stay in the prefix cache until LRU eviction. |
| 17 | Cancellation box | Cancel (if needed) | If the client disconnects, the next write fails; the server sends `cancel` through the channel; the engine frees the blocks at the next step boundary. |
| 18 | 12 | Observability | TTFT and TPOT histograms are updated; one JSON log line with all timestamps is written. |

## 6. Threads, processes and key interfaces

### 6.1 v0.x: one process

| Thread | Count | Owns | Talks to |
|---|---|---|---|
| HTTP threads (cpp-httplib pool) | One per open connection (15-60 on the 8-core/16-thread laptop; set from max streams) | One request each: parse, auth, template, tokenize, detokenize, SSE | Engine thread, only through `EngineChannel` |
| Engine thread | 1 | All scheduler state, KV block pool, prefix index, model runner, device streams | Executor and devices; channel for messages |
| Watchdog | 1 (small) | Reads the engine's step heartbeat | Logs (soft limit) or exits the process (hard limit) |
| Metrics | none of its own | Atomics written by any thread; `/metrics` read by an HTTP thread | - |

Rule: no locks around engine state, because only the engine thread touches it
([ADR-0017](../adr/0017-token-budget-step-scheduler.md)). On a sticky GPU error the process exits
non-zero with a clear message; Docker, systemd or Kubernetes restarts it
([ADR-0012](../adr/0012-staged-process-model.md)).

### 6.2 v1.0: front process + engine worker (Should, on by default when it lands)

```
 ┌──────────── front process ─────────────┐        ┌────────── worker process ──────────┐
 │ HTTP threads · auth · limits · template │  IPC   │ engine thread · scheduler · KV pool │
 │ tokenizer · detokenizer · /metrics      │◀──────▶│ model runner · ops registry · device│
 │ supervisor (spawns, watches, restarts)  │ Engine │                                     │
 └─────────────────────────────────────────┘ Channel└─────────────────────────────────────┘
```

- `EngineChannel` gets an IPC implementation; the engine request API does not change.
- If the worker dies, the front keeps `/health` up, returns 503 for new requests, fails in-flight
  requests cleanly, and restarts the worker (which reloads weights).
- No orphan holds VRAM: `PR_SET_PDEATHSIG` on Linux, a Job Object with `KILL_ON_JOB_CLOSE` on
  Windows, and the worker exits on channel EOF ([ADR-0012](../adr/0012-staged-process-model.md)).

### 6.3 Key interfaces (sketches, not final code)

These show the shape and the responsibilities. Names and signatures will change during the build.

**Backend layer 1: `Device`** ([ADR-0005](../adr/0005-backend-abstraction.md))
```cpp
enum class BufferKind { Weights, KV, Scratch, HostPinned };

struct DeviceCaps {            // read once; drives op selection
  DeviceKind kind;             // Cpu, Cuda, Hip
  int arch;                    // e.g. 75 for T4, 942 for MI300X
  int warp_size;               // 32 or 64: never hard-coded in kernels
  bool fp16, bf16, fp8;
  std::string isa;             // "avx2", "avx512", "neon"
};

class Device {
 public:
  static constexpr int kApiVersion = 1;
  virtual const DeviceCaps& caps() const = 0;
  virtual std::unique_ptr<Buffer> alloc(BufferKind, size_t bytes) = 0;  // start-up only
  virtual Stream& stream() = 0;
  virtual void copy_async(Buffer& dst, const void* src, size_t n, Stream&) = 0;
  virtual MemoryStats memory_stats() const = 0;  // weights / KV / workspace / free
  virtual Status last_error() const = 0;         // sticky error => fail fast
  virtual ~Device() = default;
};
```

**Backend layer 2: ops registry** ([ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [ADR-0005](../adr/0005-backend-abstraction.md))
```cpp
enum class Impl { Own, Library, CpuRef };

struct OpEntry {
  OpKind op; DType dtype; DeviceKind device; Impl impl; int rank;  // higher rank wins
  bool (*supports)(const DeviceCaps&, const OpDesc&);
  void (*launch)(const OpArgs&, Stream&);
};

class OpsRegistry {
 public:
  void add(const OpEntry&);
  // Called once per op at model load. Throws LoadError naming op, dtype and device
  // if no entry supports it. Never falls back silently.
  const OpEntry& select(OpKind, DType, const DeviceCaps&, const OpDesc&) const;
};
```

**Model registry and per-layer cache spec** ([ADR-0009](../adr/0009-model-architecture-registry-and-scope.md))
```cpp
enum class CacheKind { PagedKV, SlidingKV, Latent, State };  // v1 builds the first two

struct LayerCacheSpec { CacheKind kind; int kv_heads_local; int head_dim; int window = 0; };

struct ArchSpec {
  ModelConfig (*normalise)(const nlohmann::json& config);   // refuses unknown maths keys
  WeightNameMap weight_names;                              // file name -> our name + shard rule
  std::unique_ptr<Model> (*build)(const ModelConfig&, const ParallelConfig&);
  RopeLayout rope;
};

class ModelRegistry {
 public:
  void add(std::string arch, ArchSpec spec);   // "Qwen3ForCausalLM", "LlamaForCausalLM", ...
  const ArchSpec& find(std::string_view arch) const;  // unknown arch => clear error
};
```

**`WeightSource`** ([ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md))
```cpp
struct TensorInfo { std::string name; DType dtype; Shape shape; uint64_t offset, bytes; };

class WeightSource {           // SafetensorsSource (v0.1), GgufSource (v1.0)
 public:
  virtual std::span<const TensorInfo> tensors() const = 0;      // validated at open
  virtual std::span<const std::byte> data(const TensorInfo&) const = 0;  // mmap view
  virtual Metadata metadata() const = 0;                        // config / GGUF key-values
  virtual ~WeightSource() = default;
};
// Backends never parse files; they receive named tensors only.
```

**`Tokenizer`** ([ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md))
```cpp
class Tokenizer {              // HfTokenizer wraps the Rust shim: extern "C" ulie_tok_*()
 public:
  virtual std::vector<int32_t> encode(std::string_view text, bool add_special) const = 0;
  virtual std::string decode(std::span<const int32_t> ids, bool skip_special) const = 0;
  virtual int32_t vocab_size() const = 0;
  virtual ~Tokenizer() = default;
};
```

**`EngineChannel`** (the serving-runtime door; [ADR-0012](../adr/0012-staged-process-model.md))
```cpp
struct SubmitRequest {
  RequestId id; TenantId tenant; std::vector<int32_t> prompt;
  SamplingParams sampling; StopRules stop; int priority = 0;
};
struct TokenEvent {
  RequestId id; std::vector<int32_t> tokens;
  std::optional<Logprobs> logprobs; std::optional<FinishReason> finish;
};

class EngineChannel {          // InProcessChannel (v0.x), IpcChannel (v1.0 worker mode)
 public:
  virtual SubmitResult submit(SubmitRequest) = 0;   // QueueFull => caller returns 503
  virtual void cancel(RequestId) = 0;
  virtual bool next(RequestId, TokenEvent& out, Deadline) = 0;  // per-request stream
  virtual EngineStats stats() const = 0;
};
// Messages only: nothing shared by pointer. The same calls are exported as a small C ABI.
```

**`PrefixIndex`** ([ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md))
```cpp
class PrefixIndex {            // HashChainIndex (M3, default); RadixTreeIndex (M4, FR-K20)
 public:
  // Longest run of cached full blocks for these tokens. Every hit is token-compared,
  // so a hash collision is a miss, never wrong output.
  virtual std::vector<BlockId> match(TenantId, std::span<const int32_t> tokens) = 0;
  virtual void insert(TenantId, std::span<const int32_t> block_tokens,
                      BlockHash parent, BlockId block) = 0;
  virtual void on_evict(BlockId) = 0;
};
```

**`StepPlan` and `Executor`** ([ADR-0017](../adr/0017-token-budget-step-scheduler.md))
```cpp
struct ScheduledSeq {
  RequestId id;
  int num_new_tokens;          // prompt chunk, 1, or draft length (k-token step)
  int num_computed;            // tokens already in KV
  std::vector<BlockId> new_blocks;
  SeqGroupId group;            // n > 1 and beam search: sequences of one request (FR-S19)
};
struct BlockCopy { BlockId src, dst; };   // copy-on-write copies, one batched device copy (FR-K19)
struct StepPlan {              // plain data: can be sent to another process later
  uint64_t step_id; int total_tokens;   // total_tokens <= token budget
  std::vector<ScheduledSeq> seqs;
  std::vector<RequestId> finished, preempted;
  std::vector<BlockCopy> block_copies;  // run before this step's KV writes
  uint64_t depends_on_step;             // step whose sampled ids feed this one (overlap, FR-S21)
};

class Executor {               // LocalExecutor (v1), FakeExecutor (tests), multi-GPU later
 public:
  virtual StepResult execute(const StepPlan&) = 0;   // sampled tokens per sequence
};
```

**`Communicator`** ([distributed-inference](../research/domains/distributed-inference.md) S1-S2)
```cpp
struct ParallelConfig { int tp = 1, pp = 1, dp = 1, ep = 1, cp = 1; };  // v1 accepts all-ones

class Communicator {           // NullCommunicator (v1), ThreadCommunicator (CPU TP test),
 public:                       // NCCL / RCCL later (Phase 5)
  virtual int rank() const = 0;
  virtual int world_size() const = 0;
  virtual void all_reduce(Buffer&, DType, ReduceOp, Stream&) = 0;
  virtual void all_gather(const Buffer& in, Buffer& out, Stream&) = 0;
  virtual void reduce_scatter(const Buffer& in, Buffer& out, ReduceOp, Stream&) = 0;
  virtual void abort() = 0;
};
```

### 6.4 Design rules

These rules hold across the whole code base. They come from the ADRs; the NFR document will
carry them forward.

| ID | Rule | Priority | Verification | First milestone | Source |
|---|---|---|---|---|---|
| AR-01 | CUDA/HIP and other vendor headers appear only under `src/backends/` and `src/kernels/` (existing repo rule NFR-X6) | Must | CI include/grep check | Phase 1 | [ADR-0005](../adr/0005-backend-abstraction.md), [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| AR-02 | No Python is needed at run time | Must | Release check (no interpreter in tar/zip or image); CI grep under `src/` | Phase 1 | [ADR-0003](../adr/0003-language-cpp-core-and-server.md) |
| AR-03 | Every op has a CPU reference; every GPU kernel is tested against it | Must | Kernel test grid in CI | Phase 1 | [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) |
| AR-04 | Op selection is fixed at model load; a missing op or dtype fails at load with a clear message | Must | Unit test with a fake device with limited caps | Phase 1 | [ADR-0005](../adr/0005-backend-abstraction.md) |
| AR-05 | No silent change of device or precision | Must | Test: BF16 model on T4 caps refuses without the flag; with it runs FP16 and logs it | Phase 1 | [ADR-0005](../adr/0005-backend-abstraction.md) |
| AR-06 | Backends never parse model files; only `WeightSource` does | Must | Code review + include check | Phase 1 | [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md) |
| AR-07 | Shared kernels compile with HIP: no inline PTX, no literal warp size 32 | Must | ROCm compile-only CI + grep | Phase 1 | [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| AR-08 | One engine thread owns scheduler and KV state; no locks on it | Must | Debug-build thread-owner assert + trace-replay tests | Phase 2 | [ADR-0017](../adr/0017-token-budget-step-scheduler.md) |
| AR-09 | No device memory allocation on the per-token path | Must | Test: count allocator calls during decode | Phase 2 | [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| AR-10 | Parallel seams exist with world size 1 (`ParallelConfig`, `Communicator`, sharding rules, `StepPlan`/`Executor`) | Must | Unit test with all-ones config (Phase 2); CPU TP=2 with thread communicator matches TP=1 (Phase 4) | Phase 2 | [distributed-inference](../research/domains/distributed-inference.md) |
| AR-11 | Serving and runtime talk only through `EngineChannel`, by messages | Must | Code review + fake-engine test | Phase 3 | [ADR-0012](../adr/0012-staged-process-model.md) |
| AR-12 | Invalid input gives 4xx; no `assert` on input-derived values | Must | Fuzz targets + one negative API test per limit | Phase 3 | [ADR-0020](../adr/0020-security-model.md) |

## 7. Source tree layout (planned)

```
src/
  app/          ulie binary: serve, generate, info, bench sub-commands; config loading
  api/          OpenAI request/response structs, SSE writer, endpoint handlers, <think> splitter
  server/       HttpServer wrapper, auth, limits, chat templates, admission, detokenizer,
                health/ready/drain, supervisor (worker mode)
  engine/       EngineChannel (+ C ABI), engine loop, scheduler, Policy, StepPlan, Executor,
                model runner, sampler params, watchdog
  cache/        block pool, block tables, PrefixIndex, eviction, memory estimator
  models/       architecture registry, config normaliser, layer blocks, per-model entries
  weights/      WeightSource, safetensors reader, GGUF reader, checksum check
  tokenizer/    Tokenizer interface, HF shim wrapper, (optional) own BPE
  ops/          ops registry, op descriptors (vendor-neutral)
  kernels/      cpu/ reference and AVX2/NEON kernels; gpu/ CUDA C++ kernels built for CUDA and HIP;
                gpu_compat.h; registration of every kernel        <- vendor headers allowed
  backends/     cpu/, cuda/, hip/: Device, Buffer, Stream, Event, BLAS wrappers, device
                detection, NVTX/ROCTx markers                     <- vendor headers allowed
  dist/         ParallelConfig, Communicator, NullCommunicator, ThreadCommunicator
  obs/          Metrics registry, Prometheus writer, JSON logs, ULIE_RANGE macro (no vendor code)
  core/         tensor view, dtypes, Status/errors, small utilities
rust/tokenizer-shim/   Rust extern "C" wrapper over HF tokenizers (Cargo.lock committed)
tests/          GoogleTest unit, kernel-vs-CPU grids, golden model tests, fault injection
fuzz/           libFuzzer targets: safetensors, GGUF, config.json, tokenizer.json, templates, request JSON
bench/          ulie-bench, roofline probes, comparison scripts (vLLM, llama.cpp, SGLang)
tools/          Python only: HF reference logits, converters, charts, SBOM merge
deploy/         Dockerfiles, Grafana dashboard JSON, K8s example (later)
results/        raw benchmark results + environment files per version
docs/           this file, ADRs, research, PRD
```

| Folder | Parts (section) |
|---|---|
| `src/api/` | 4.1 |
| `src/server/` | 4.2, reliability and security parts of 4.8 |
| `src/engine/` | 4.3 |
| `src/cache/` | 4.4 |
| `src/models/`, `src/weights/`, `src/tokenizer/` | 4.5 |
| `src/ops/`, `src/kernels/` | 4.6 |
| `src/backends/`, `src/dist/` | 4.7 |
| `src/obs/`, `src/app/` (config) | 4.8 |

Rule AR-01: CUDA, HIP and other vendor headers appear only in `src/backends/` and `src/kernels/`.
Everything else depends only on our interfaces.

## 8. How the design meets the six goals

| Goal (brief) | How the design meets it | Where | Honest limit |
|---|---|---|---|
| 1. Hardware agnostic | Two-layer backend interface; ops registry with capability checks; HIP-portable CUDA; CPU reference for every op; tiered support | 4.6, 4.7; [ADR-0005](../adr/0005-backend-abstraction.md), [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md), [ADR-0008](../adr/0008-platform-support-tiers.md) | v1 validates CPU + NVIDIA, and AMD MI300X at milestones only |
| 2. Model agnostic | Architecture registry, config normaliser, per-layer cache spec, `WeightSource` for safetensors and GGUF | 4.4, 4.5; [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md) | v1 covers Llama-layout dense, sliding window and MoE; hybrids, MLA and vision later |
| 3. Environment agnostic | One native binary, no Python; tar/zip without admin; Docker images; config by flags, env or YAML; Linux, Windows and macOS CPU in CI | 4.8, 7; [ADR-0003](../adr/0003-language-cpp-core-and-server.md), [ADR-0013](../adr/0013-configuration-flags-env-yaml.md), [ADR-0014](../adr/0014-deployment-and-hosting.md) | Windows GPU and K8s are lightly tested |
| 4. Performance | Paged KV; continuous batching with chunked prefill; prefix cache; FlashInfer fast path; CUDA graphs; int8/FP8 KV; INT4 weights; roofline reporting | 4.3, 4.4, 4.6; [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md) | Will not beat vLLM or llama.cpp everywhere; measured and reported honestly |
| 5. Production reliable | Bounded admission + 503; cancellation; input limits; fail fast on sticky GPU errors; watchdog; drain; worker mode by v1.0; fault-injection tests; no silent fallback | 4.2, 4.8, 6; [ADR-0012](../adr/0012-staged-process-model.md), [ADR-0020](../adr/0020-security-model.md) | A sticky CUDA error cannot be recovered inside the process ([reliability](../research/domains/reliability.md)) |
| 6. Extensible | Registries for models, ops, policies, grammar backends, tool parsers; versioned backend interface; seams for TP, speculative decoding and disaggregation | 4.3-4.7, 6.3 | No frozen plugin ABI yet; new backends are added in-tree until then |

Source for the table: [recommended-stack](../research/recommended-stack.md), "How the six goals are
met".

### Designed for, not built in v1

| Item | Seam that keeps the door open | Earliest |
|---|---|---|
| Intel GPU (SYCL / oneDNN) | New `Device` + ops registry entries; dynamic loading later | Later, as a plugin ([ADR-0008](../adr/0008-platform-support-tiers.md)) |
| Apple Metal / MLX | Same; macOS arm64 CPU is Tier 2 today | Later ([ADR-0008](../adr/0008-platform-support-tiers.md)) |
| Vulkan, possible ggml adapter | Same | Later spike ([llama-cpp](../research/engines/llama-cpp.md)) |
| NPUs (Qualcomm QNN, others), OpenVINO, TensorRT | Whole-model `ModelBackend` kind beside layer 1 | After v1 ([ADR-0005](../adr/0005-backend-abstraction.md)) |
| Tensor parallelism | `ParallelConfig`, `Communicator`, per-weight sharding rules, layers and KV sized from local heads | Phase 5: TP=2 on Kaggle 2x T4, then TP=4 rented ([distributed-inference](../research/domains/distributed-inference.md)) |
| Multi-node, pipeline/expert/context parallelism | Serialisable `StepPlan` + `Executor`; IPC `EngineChannel` | Out of scope on this budget ([feasibility](../research/feasibility.md) section 3) |
| Disaggregated prefill/decode | KV export/import hook | Won't in v1 |
| Hybrid linear attention, Mamba-2 hybrids, MLA | `State` and `Latent` cache kinds | First after v1 ([ADR-0009](../adr/0009-model-architecture-registry-and-scope.md)) |
| Speculative decoding | k-token steps with rollback | Phase 5 |
| Multimodal (vision) | `inputs_embeds` hook | Phase 5+ |
| Python bindings | The C API | v1.x ([decisions](../decisions.md) D21) |

## 9. Hardware and backend support tiers

From [ADR-0008](../adr/0008-platform-support-tiers.md) (D13).

| Tier | Platforms | What it means | Where tested |
|---|---|---|---|
| Tier 1 | Linux x86-64 CPU (AVX2 baseline, AVX-512 variant) | Built and tested every release; benchmarks published | Laptop, GitHub runners |
| Tier 1 | Linux + NVIDIA sm_75 (T4) to sm_90 | Same | Kaggle T4 (free); rented RTX 3090/4090/L4 at milestones |
| Tier 2 | Linux arm64, Windows x64, macOS arm64 CPU | Built and tested in CI; no performance claims | Free GitHub runners |
| Tier 2 | Windows + CUDA | Built in CI, not GPU-tested | GitHub runners (build only) |
| Tier 2 | Linux AMD ROCm (MI300X, gfx942) | Once a milestone run passes | Rented MI300X ($2.39/h) at milestones |
| Designed for | Intel GPU (SYCL), Apple Metal, Vulkan, NPUs | Interface allows them; no code in v1 | - |
| Not in v1 | OpenVINO, QNN, TensorRT | Possible whole-model delegate after v1 | - |
| Never | Pre-Turing NVIDIA (includes Kaggle P100) | CUDA 13 cannot target it | - |

Precision by hardware ([stack](../research/recommended-stack.md) section 8): FP32 is the CPU
reference; T4 runs FP16 (no BF16 or FP8 compute); Ampere/Ada add BF16; L4 (sm89) adds FP8 KV.

## 10. Glossary

| Term | Meaning |
|---|---|
| ADR | Architecture decision record: one page with the context, options, choice and checks for one decision. In [adr/](../adr/README.md) |
| Admission | Deciding whether a new request may enter the queue now |
| Arithmetic intensity | Maths operations per byte of memory moved. Below about 1, a kernel is memory-bound |
| Architecture registry | Table from a model's architecture string to the code that builds it |
| ASan / UBSan | Compiler tools that catch memory errors and undefined behaviour at run time |
| AVX2 / AVX-512 / NEON | Vector instruction sets: AVX2 and AVX-512 on x86 CPUs, NEON on ARM CPUs |
| AWQ / GPTQ | Two common ways to store weights in 4 bits (INT4 weight-only quantization) |
| Backend | The code for one kind of hardware (CPU, CUDA, HIP) behind the `Device` interface |
| Backpressure | Telling clients "busy" (503) instead of accepting more work than can be done |
| BF16 / FP16 / FP32 / FP8 | Number formats of 16, 16, 32 and 8 bits. BF16 keeps FP32's range with less precision |
| BLAS | Standard library interface for matrix maths (cuBLAS, hipBLAS, OpenBLAS) |
| Beam search | Keep the `n` best partial answers each step by total logprob (FR-S20, M4) |
| Block (KV block) | Fixed-size piece of KV memory for a set number of tokens (for example 16) |
| Block table | A request's list of block numbers, in order |
| C ABI | A plain-C function interface that any language can call |
| Chat template | Jinja template shipped with a model that turns chat messages into one prompt string |
| Chunked prefill | Splitting a long prompt over several steps so other requests keep moving |
| CK / aiter | AMD libraries with fast attention kernels |
| CLI11 | C++ library for command-line flags |
| Collective | A multi-GPU operation such as all-reduce or all-gather |
| `Communicator` | Our interface over collectives (NCCL, RCCL, or a no-op for one GPU) |
| Compute-bound | Limited by maths speed, not memory speed (for example large GEMMs, prefill attention) |
| Continuous batching | Adding and removing requests from the running batch at every step |
| Copy-on-write (CoW) | Sequences share KV blocks; a write into a shared block (ref count > 1) copies it first. Used for `n` > 1 and beam search (FR-K19) |
| CPU twin | The plain C++ CPU version of a GPU kernel, used as its test reference over a shape grid |
| cpp-httplib | Small header-only C++ HTTP library |
| CSR | Compressed sparse row: a compact way to store many variable-length lists (here, block tables) |
| CUDA | NVIDIA's GPU programming platform |
| CUDA graph | A recorded sequence of GPU launches replayed with one call, to cut launch overhead |
| Decode | Generating output tokens one at a time after the prompt is processed |
| Detokenizer | Turns token ids back into text |
| `Device` | Our interface for one piece of hardware: memory, streams, events, stats |
| dtype | Data type of numbers in a tensor (FP16, BF16, INT8 ...) |
| `EngineChannel` | The only door between serving and the engine: messages in, token streams out |
| Engine thread | The one thread that runs the scheduler, KV manager and model |
| Eviction | Freeing cached blocks no request uses, oldest first (LRU) |
| `Executor` | Runs a `StepPlan` on the device(s) and returns sampled tokens |
| FCFS | First come, first served |
| FlashAttention | A tiled, memory-saving attention algorithm; FlashAttention-2 is a library for it |
| FlashInfer | Apache-2.0 library of fast attention and sampling kernels for NVIDIA GPUs |
| Fuzzing | Feeding random, broken inputs to a parser to find crashes (libFuzzer) |
| GEMM / GEMV | Matrix-matrix / matrix-vector multiply |
| GGUF | llama.cpp's single-file model format, often with quantized weights (Q4_K, Q8_0 ...) |
| GQA | Grouped-query attention: several query heads share one key/value head |
| HIP | AMD's CUDA-like GPU language; most CUDA code compiles with it |
| HF | Hugging Face (the model hub and its libraries) |
| INT4 / int8 | 4-bit and 8-bit integer formats used to shrink weights or the KV cache |
| IPC | Inter-process communication: messages between two processes |
| ITL | Inter-token latency: time between two streamed tokens |
| Jinja | Template language used by model chat templates |
| Kernel | A function that runs on the GPU (or a tuned CPU routine) |
| KV cache | Stored keys and values from attention for tokens already processed |
| libFuzzer | The fuzzing engine built into Clang |
| Logits / logprobs | Raw scores for every token / their log-probabilities |
| LRU | Least recently used: the oldest unused item goes first |
| Marlin | Fast INT4 x FP16 GEMM kernel for NVIDIA GPUs |
| Memory-bound | Limited by memory speed, not maths speed (norms, RoPE, decode attention) |
| MI300X | AMD data-centre GPU (architecture gfx942) |
| mmap | Mapping a file into memory so it is read on demand |
| MoE | Mixture of Experts: each token uses only a few of many MLP "experts" |
| NCCL / RCCL | NVIDIA / AMD libraries for multi-GPU collectives |
| nlohmann::json | Popular C++ JSON library |
| NVTX / ROCTx / ITT | Marker APIs that label time ranges in NVIDIA, AMD and Intel profilers |
| Op | One maths operation of the model (RMSNorm, GEMM, attention, sampling ...) |
| Ops registry | Table from op x dtype x device capability to an implementation, chosen at load |
| OpenAI-compatible | Same URLs and JSON as OpenAI's API, so its clients work unchanged |
| Paged KV / PagedAttention | Storing the KV cache in fixed blocks addressed through block tables |
| Overlap scheduling | Plan step N+1 on the CPU while the GPU runs step N (FR-S21, M4) |
| Parallel sampling | One prompt, `n` answers; the prompt is prefilled once and its blocks are shared |
| Persistent batch | Keeping each request's state in a fixed row across steps, to avoid rebuilding inputs |
| Pickle | Python's object format; loading it can run code, so ULIE refuses it |
| Preemption | Removing a running request to free memory; here it is recomputed later |
| Prefill | Processing the prompt tokens (all at once or in chunks) before decode |
| Prefix cache | Reusing KV blocks for identical opening tokens across requests |
| `PrefixIndex` | Our interface for finding cached prefix blocks (hash chain first; radix tree in M4) |
| PD disaggregation | Prefill and decode on different GPUs |
| Prometheus / Grafana | Metrics store that scrapes `/metrics` / dashboard tool on top of it |
| Quantization | Storing numbers in fewer bits to save memory and bandwidth |
| Radix tree / RadixAttention | SGLang's prefix index: a tree of token runs that splits where prompts diverge (FR-K20, M4) |
| Ref count | Number of requests using a block; the block is free at zero |
| RMSNorm | A normalisation layer used in Llama-style models |
| ROCm | AMD's GPU software stack (includes HIP) |
| RoPE | Rotary position embedding: encodes token position by rotating query and key vectors |
| Roofline | The speed limit set by peak maths or peak memory bandwidth; we report % of measured peak |
| Safetensors | Hugging Face's simple, code-free weight file format |
| Sampler | Picks the next token from the logits (greedy, temperature, top-k, top-p, min-p) |
| SBOM | Software bill of materials: list of every dependency and its licence |
| Scheduler | Decides each step which requests run and how many tokens each gets |
| Sequence group | The `n` sequences of one request, scheduled, preempted and cancelled together (FR-S19) |
| SiLU-mul | The gated activation in SwiGLU MLPs |
| Sliding window | Attention that looks back only a fixed number of tokens |
| sm_75 / sm_89 / sm_90 | NVIDIA architecture numbers: Turing (T4), Ada (L4, RTX 4090), Hopper (H100) |
| Spike | A short experiment to answer one question before building (for example S1: FlashInfer from C++ on T4) |
| SSE | Server-Sent Events: a simple HTTP way to stream text chunks to a client |
| `StepPlan` | Plain-data description of one step: which requests, how many tokens, which blocks |
| Sticky error | A GPU error after which the process must restart (for example illegal memory access) |
| Supervisor | The part of the front process that starts, watches and restarts the engine worker |
| T4 | NVIDIA Turing GPU (sm_75), free on Kaggle; FP16 only, no BF16 or FP8 |
| Tenant salt | A per-tenant value mixed into prefix-cache hashes so tenants never share blocks |
| Tensor parallelism (TP) | Splitting each layer's weights across GPUs |
| Token | The unit a model reads and writes: a word piece, as an integer id |
| Token budget | Maximum number of tokens processed in one step, across all requests |
| Tokenizer | Turns text into token ids and back |
| TPOT | Time per output token after the first: (end-to-end time - TTFT) / (output tokens - 1) |
| TTFT | Time to first token |
| Watchdog | Timer that notices when the engine stops making steps |
| Warp / wavefront | Group of GPU threads run together: 32 on NVIDIA, 64 on MI300X |
| `WeightSource` | Our interface that reads a model file and hands out named tensors |
| Worker mode | v1.0 layout: front process + engine worker process |
| XGrammar | C++ library for grammar-constrained (structured) output |
| YAML | Text format for the optional config file |

## 11. Check your understanding

1. Why does ULIE store the KV cache in fixed-size blocks instead of one long buffer per request?
2. A new request arrives while 20 others are decoding. Does it wait for them all to finish?
3. A user loads a BF16 model on a Kaggle T4. What happens, and why?
4. Which parts of ULIE may include CUDA or HIP headers, and why does that matter?
5. What happens in v0.x when a kernel causes an illegal memory access? What changes in v1.0?
6. Two requests start with the same 1,000-token system prompt. How does ULIE avoid computing it
   twice, and how does it make sure a hash collision never gives wrong output?

<details>
<summary>Answers</summary>

1. Blocks are like numbered parking bays: a request takes only the bays it needs, they need not
   be next to each other, and freed bays are reused at once. This cuts waste from 60-80% to under
   4% and lets requests share blocks ([ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md)).
2. No. With continuous batching the scheduler adds it at the next step if the token budget and KV
   blocks allow. A long prompt is split into chunks so the decoding requests keep moving
   ([ADR-0017](../adr/0017-token-budget-step-scheduler.md)).
3. Load fails with a clear message, because the T4 has no BF16 compute and the ops registry finds
   no BF16 entry. With `--dtype fp16` or `--allow-fallback` it runs in FP16 and logs that. ULIE
   never changes precision silently ([ADR-0005](../adr/0005-backend-abstraction.md)).
4. Only `src/backends/` and `src/kernels/`. Everything else uses our interfaces, so adding new
   hardware means adding a backend and registry entries, not changing the engine (rule AR-01).
5. In v0.x the process logs a clear error and exits; Docker, systemd or Kubernetes restarts it.
   In v1.0 worker mode the front process stays up, returns 503 for new requests, and restarts the
   engine worker ([ADR-0012](../adr/0012-staged-process-model.md)).
6. The prefix cache hashes each full block of tokens (chained to the previous block's hash, with
   a tenant salt). The second request finds the matching blocks and reuses them by bumping their
   ref counts. Every hit is also compared token by token, so a collision becomes a miss, never
   wrong output ([ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md)).

</details>
