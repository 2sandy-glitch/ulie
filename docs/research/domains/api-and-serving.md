# Domain 9: API and serving architecture

**Priority:** High · **Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Feeds PRD sections:** Functional (API); Security; Reliability

Scope as given: [brief.md, domain 9](../brief.md). This note holds the analysis.

## Plain-English summary
- **Speak OpenAI's language, over plain HTTP.** Almost every LLM client (the `openai` SDKs, LangChain, LiteLLM, IDE plugins) talks to `POST /v1/chat/completions` over HTTP with Server-Sent Events (SSE) for streaming. vLLM, SGLang and llama.cpp all do this. tinyserve should too, from the first server release.
- **Chat Completions first, Responses later.** OpenAI now recommends its newer Responses API for new projects, and an open, vendor-neutral version of it ("Open Responses") exists. But Chat Completions is still supported and is what open-source tools use most. Build Chat Completions well; add a *stateless* Responses subset afterwards.
- **No gRPC, WebSocket or own Python SDK in v1 (R8).** No public client needs them. The official `openai` Python SDK already works against any compatible server by changing `base_url`. gRPC is worth it later only as an *internal* link between processes.
- **The server language matters less than the boundary (R1).** Python API servers are a measured bottleneck at very high load (vLLM is moving its front end to Rust for that reason). At tinyserve's scale (one T4, tens of users) that will not show. The real question is effort and "one binary". Recommendation: keep the HTTP layer in C++ inside the same binary (as llama.cpp does), behind a narrow "tokens in, tokens out" engine interface, so a Python or Rust front end can be added later without a rewrite.
- **One process in v1, but built to split (R9).** Keep HTTP threads and the engine thread apart and talk only through a bounded queue and per-request streams. On a fatal engine error, fail fast and let Docker/systemd/Kubernetes restart the process. A separate supervisor process comes later. Splitting processes alone does not give recovery: vLLM splits them and still treats an engine crash as unrecoverable.
- **Reuse grammar engines; don't write one.** For JSON-schema outputs and tool calling, use a grammar library (xgrammar or llguidance) behind a small interface. Both are mature and used by the big engines.
- **Secure by default.** Bind to localhost, optional API keys that protect *every* endpoint except health checks (vLLM's docs show what goes wrong otherwise), a bounded queue that returns `429` with `Retry-After`, and strict request limits.

## Questions to answer
- OpenAI Chat Completions and Completions compatibility: fields, streaming format, errors
- Responses API: target or not
- REST vs gRPC vs WebSocket/SSE
- Auth, API keys, rate limiting, request validation
- Structured outputs and tool calling: v1 or later
- Server implementation choice (language, library) and its effect on latency (links to the language decision)
- Multimodal request schemas: what to accept and when
- Process model of the serving layer (R9) and a Python SDK (R8)

## Sources
All checked 2026-11-24. Numbered so findings can cite them as [S#].

| # | Source | Type |
|---|---|---|
| S1 | [OpenAI: Create chat completion (API reference)](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) | Official spec |
| S2 | [OpenAI: Chat Completions streaming events](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events) | Official spec |
| S3 | [OpenAI: Migrate to the Responses API](https://developers.openai.com/api/docs/guides/migrate-to-responses) | Official docs |
| S4 | [OpenAI: Responses WebSocket mode](https://developers.openai.com/api/docs/guides/websocket-mode) | Official docs |
| S5 | [OpenAI: Rate limits guide](https://developers.openai.com/api/docs/guides/rate-limits) | Official docs |
| S6 | [Open Responses specification](https://www.openresponses.org/specification) | Open spec |
| S7 | [InfoQ: OpenAI releases Open Responses (2 Feb 2026)](https://www.infoq.com/news/2026/02/openai-open-responses) | News |
| S8 | [vLLM docs: Online serving (endpoint list)](https://docs.vllm.ai/en/latest/serving/online_serving/) | Official docs |
| S9 | [vLLM GitHub releases](https://github.com/vllm-project/vllm/releases) | Release notes |
| S10 | [vLLM docs: Security](https://docs.vllm.ai/en/latest/usage/security/) | Official docs |
| S11 | [vLLM docs: Structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/) | Official docs |
| S12 | [vLLM docs: Architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview/) | Official docs |
| S13 | [vLLM repo: `rust/` frontend](https://github.com/vllm-project/vllm/tree/main/rust) | Source code |
| S14 | [vLLM RFC #40846: Rust front end](https://github.com/vllm-project/vllm/issues/40846) | Design RFC with benchmarks |
| S15 | [vLLM API docs: engine exceptions (`EngineDeadError`)](https://docs.vllm.ai/en/stable/api/vllm/v1/engine/exceptions/) | Source docs |
| S16 | [vLLM forum: "V1 engine child process dies unnoticed"](https://discuss.vllm.ai/t/v1-engine-child-process-dies-unnoticed-check-health-is-a-no-op/856) | User report (secondary) |
| S17 | [SGLang docs: Server arguments](https://docs.sglang.io/docs/advanced_features/server_arguments) | Official docs |
| S18 | [SGLang docs: Model gateway (router)](https://docs.sglang.io/docs/advanced_features/sgl_model_gateway) | Official docs |
| S19 | [llama.cpp: server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) | Source docs |
| S20 | [llama.cpp: function-calling doc](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md) | Source docs |
| S21 | [Hugging Face TGI repo (archived)](https://github.com/huggingface/text-generation-inference) | Source |
| S22 | [XGrammar repo](https://github.com/mlc-ai/xgrammar) | Source |
| S23 | [llguidance repo](https://github.com/guidance-ai/llguidance) | Source |
| S24 | [outlines-core repo](https://github.com/dottxt-ai/outlines-core) | Source |
| S25 | PyPI JSON API (`https://pypi.org/pypi/<name>/json`) for xgrammar, llguidance, outlines-core, fastapi, uvicorn, granian, openai, grpcio, sse-starlette | Package registry |
| S26 | crates.io API (`https://crates.io/api/v1/crates/<name>`) for axum, tonic, hyper, tokenizers, minijinja, llguidance | Package registry |
| S27 | [cpp-httplib repo](https://github.com/yhirose/cpp-httplib) | Source |
| S28 | [Drogon repo](https://github.com/drogonframework/drogon) | Source |
| S29 | [TensorRT-LLM blog 12: guided + speculative decoding](https://nvidia.github.io/TensorRT-LLM/1.3.0rc24/blogs/tech_blog/blog12_Combining_Guided_Decoding_and_Speculative_Decoding.html) | Vendor engineering blog |
| S30 | [TensorRT-Edge-LLM C++ API: GuidedDecoder](https://nvidia.github.io/TensorRT-Edge-LLM/latest/cpp_api/runtime/guidedDecoder.html) | Vendor docs |
| S31 | [WHATWG HTML: Server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html) | Standard |
| S32 | [AlphaSignal summary of the vLLM Rust front end (26 May 2026)](https://alphasignal.ai/news/vllm-s-rust-frontend-beats-32-python-processes-with-a-single-one) | News (secondary; numbers match S14) |

## Findings

### F1. The OpenAI Chat Completions contract (what "compatible" means)
Source: [S1], [S2] (checked 2026-11-24).

| Area | What the spec says | Note for tinyserve |
|---|---|---|
| Messages | `messages[]`; user `content` is a string **or** an array of parts: `text`, `image_url` (`url` or base64 data URI, `detail`), `input_audio` (base64 `data`, `format` wav/mp3), `file` | Accept the array form from day one (many clients send it even for text). Non-text parts → clear 400 until multimodal lands |
| Length | `max_tokens` is **deprecated** in favour of `max_completion_tokens` | Accept both; prefer the new one |
| `n` | 1–128, default 1; newer OpenAI models reject an explicit `n` | `n=1` only in v1 is acceptable; return 400 otherwise |
| Structured output | `response_format`: `text`, `json_object` (old JSON mode), `json_schema` (`name`, `schema`, `strict`; strict supports a JSON Schema subset) | Needs a grammar engine (F6) |
| Tools | `tools` (function tools with JSON Schema `parameters`, `strict`; also "custom" tools with a text/grammar format), `tool_choice` (`none`/`auto`/`required`/named/`allowed_tools`), `parallel_tool_calls` (default true) | Needs chat-template + output parser per model family (F7) |
| Streaming | SSE; chunks of type `chat.completion.chunk`; with `stream_options.include_usage` a final chunk carries `usage` and an **empty** `choices` array before `data: [DONE]`; the usage chunk may be missing if the stream is cut | Exactly what clients parse; must be byte-compatible |
| New stream option | `stream_options.include_obfuscation` (random padding, on by default at OpenAI) | Safe to ignore (field accepted, no-op); mark as an explicit decision |
| Logprobs | `logprobs` bool, `top_logprobs` 0–20 | "Could" in v1 |
| Reasoning | `reasoning_effort`: `none`…`max` | For reasoning models later; accept and ignore if unsupported |
| Deprecated | `functions`/`function_call` → `tools`/`tool_choice`; `user` → `safety_identifier` | Accept old names only if cheap; low priority |

The legacy `POST /v1/completions` (raw prompt) is still served by vLLM [S8] and llama.cpp [S19]. It is the easiest endpoint to test sampling correctness against Hugging Face outputs, so it is worth keeping.

### F2. The Responses API and Open Responses
- OpenAI: "While Chat Completions remains supported, Responses is recommended for all new projects." The Assistants API "was officially sunset on August 26, 2026." [S3] (checked 2026-11-24).
- Responses differs in kind, not just in field names [S3]:
  - typed `input`/`output` **items** (`message`, `reasoning`, `function_call`, `function_call_output`) instead of `messages`/`choices`;
  - no `n`;
  - optional server-side state (`store`, `previous_response_id`);
  - hosted tools (web search, file search, code interpreter, MCP…);
  - streaming as typed **semantic events** (`response.output_text.delta`, `response.function_call_arguments.delta`, `response.completed`, `error`), not raw deltas.
- **Open Responses** is an open spec derived from the Responses API, published as OpenAPI 3.1 with acceptance tests; current version 2026-04-24 (previous 2026-01-15); "a Series of LF Projects, LLC" [S6] (checked 2026-11-24). InfoQ (2 Feb 2026) lists vLLM, Ollama and LM Studio as early adopters [S7].
  - Compliant servers: JSON in/out; `text/event-stream` with a terminal event (`response.completed`/`failed`/`incomplete`); item lifecycle rules; standard error envelope incl. `previous_response_not_found`; provider extensions prefixed with a slug. `previous_response_id` is **optional**; with `store=false` there is no persisted state [S6].
  - A superset implementation counts as compliant [S6].
  - Sources disagree on whether it now sits under the Agentic AI Foundation; the spec page itself only says LF Projects. **Unverified.**
- vLLM serves `POST /v1/responses` [S8]; v0.34.0 added a **stateless** Responses API to its Rust front end, and v0.32.0 made a breaking rename of Responses reasoning stream events [S9] (checked 2026-11-24). The second point shows the surface is still moving.
- llama.cpp's README lists "responses" as a supported route, but I could not confirm the exact path or coverage. **Unverified** [S19].

### F3. Transports: SSE, WebSocket, gRPC
| Transport | Who uses it for LLM serving | Evidence | Verdict for tinyserve |
|---|---|---|---|
| HTTP/1.1 + JSON + **SSE** | OpenAI Chat Completions and Responses, vLLM, SGLang, llama.cpp | [S2], [S6], [S8], [S19] | The standard. Simple text format (`data:`/`event:`/`id:`/`retry:` lines, blank line ends an event) [S31]. Works through proxies and `curl` |
| **WebSocket** | OpenAI Responses "WebSocket mode" for long, tool-heavy agent loops: one connection to `/v1/responses`, `response.create` events, up to ~40% faster end-to-end for 20+ tool calls (vendor figure), 60-minute connection cap, up to 16 in-flight responses per connection [S4]. Open Responses added an optional WebSocket transport in its 2026-04-24 version (its page says one in-flight response at a time) [S6] | [S4], [S6] (checked 2026-11-24) | Real but niche, and only for Responses. The gain comes from *not resending context*, which needs server-side state. Defer |
| **gRPC** | vLLM: gRPC entrypoint added v0.14.0, `--grpc` flag in v0.18.0 (per release-note summaries, not re-read at source; **partly unverified**); the Rust front end exposes `vllm.Inference/Control/Render` gRPC services with `--grpc-port` and gRPC health checks for Kubernetes [S13]. SGLang's Rust gateway talks gRPC to its workers with tokenizer and parsers in the gateway [S18 via search summary; **partly unverified**]. TGI used gRPC between its Rust router and Python shards [S21] | [S13], [S18], [S21] | Used **inside** systems (router ↔ engine), not by end clients. vLLM's own docs: "The gRPC interface has no authentication" — restrict it by network [S10] |

Conclusion: every public client path is HTTP + SSE. gRPC appears where a system has split into processes or a router fans out to many engines.

### F4. How the reference engines build their servers
| Engine | Server stack | Process model | Source (checked 2026-11-24) |
|---|---|---|---|
| **llama.cpp** | C++, **cpp-httplib** + nlohmann::json, in the same binary. OpenAI chat/completions/embeddings/rerank, Anthropic Messages, native endpoints, `--api-key` (list or file; `/health` stays public), grammars and JSON schema, tool calling via `--jinja`, `--metrics`, SSL | One process: HTTP threads + one main loop serving `--parallel N` slots with continuous batching | [S19], [S20] |
| **vLLM** (latest v0.34.0, released 16 Nov) | Python API server (FastAPI-style ASGI) by default; **experimental Rust front end** (axum HTTP, gRPC services, chat templates, tool/reasoning parsers, tokenizer and incremental detokenizer) enabled with `VLLM_USE_RUST_FRONTEND=1`, still talking to the Python engine over ZMQ | Separate processes: API server(s) ↔ EngineCore (one per DP rank) ↔ one GPU worker per GPU; `--api-server-count` to scale the front end | [S9], [S12], [S13], [S14] |
| **SGLang** | Python HTTP server; separate Rust **model gateway** (router) with circuit breakers (`--cb-threshold`) and retries (`--retry-max-attempts`); `--api-key` plus a separate `--admin-api-key` for control endpoints; `--tokenizer-worker-num` | Multi-process (tokenizer manager, scheduler, detokenizer); gateway in front for DP | [S17], [S18] |
| **TGI** | Rust router + Python model shards over gRPC | Multi-process | [S21]. **Repo archived 21 Mar 2026; "now in maintenance mode"** |

### F5. Front-end overhead: what the evidence actually shows (feeds R1)
The best primary evidence is vLLM's own RFC [S14] (checked 2026-11-24). Qwen3-0.6B, DP=4 on 4× GB200, vLLM 0.19.0, concurrency 1024. The author says this setup "is not realistic" and is meant to show the Python ceiling.

| Workload | Front end | Req/s | P50 TTFT |
|---|---|---|---|
| Decode/streaming-heavy | Rust, 1 process | 559.8 | 50.5 ms |
| | Python, 4 API servers (default) | 509.6 | 166.0 ms |
| | Python, 16 API servers | 521.8 | 59.0 ms |
| Preprocess-heavy (~10K-token prompts, warm prefix cache) | Rust, 1 process | 837.0 | 596.9 ms |
| | Python, 4 API servers | 162.2 | 6,076 ms |
| | Python, 32 API servers | 786.0 | 657.2 ms |

What this means:
- The Python front end becomes the bottleneck when the GPU is very fast, the model tiny and concurrency huge. The causes named are the asyncio event loop, GC and the GIL [S14].
- The fix vLLM chose is a compiled front end. It did **not** move the engine. Tokenization, chat templates and detokenization moved with the front end [S13].
- The same direction shows elsewhere: SGLang's router and gRPC path are Rust [S18]; TGI's router was Rust [S21]; llama.cpp is C++ end to end [S19].
- **At tinyserve's scale the effect is small.** One T4 running a 0.5–7B model serves tens of concurrent streams, not 1024. A Python front end would add some milliseconds of TTFT, not seconds. So R1 should be decided on effort, packaging and the learning goal, not on front-end speed. (This is a reasoned estimate; I did not measure it.)

### F6. Structured outputs: grammar engines
Versions from PyPI [S25] and crates.io [S26] (checked 2026-11-24).

| Library | Latest | Licence | Core / APIs | Who uses it | Claims |
|---|---|---|---|---|---|
| **XGrammar** | 0.2.9 (PyPI, 9 Nov 2026); "XGrammar-2" announced 2026/05 | Apache-2.0 | C++ core; Python, C++, JavaScript, Swift APIs | Default structured-output backend of vLLM, SGLang, TensorRT-LLM, MLC-LLM; also OpenVINO GenAI, Modular MAX [S22] | "near-zero overhead" in JSON generation [S22] (no figures on the page) |
| **llguidance** | 1.9.1 (PyPI and crates.io, 30 Sep 2026); v1.0.0 since 2025-06-23 | MIT | Rust core; C/C++ API; Python bindings; needs Rust ≥1.87 to build | OpenAI Structured Outputs (JSON Schema, since May 2025), llama.cpp (Feb 2025), vLLM (v0.8.2), SGLang (v0.4.4), onnxruntime-genai, mistral.rs, Chromium [S23] | ~50 µs CPU per token for a 128k vocabulary; <1% of masks over 1 ms on JSONSchemaBench [S23] |
| **outlines-core** | 0.2.14 (PyPI, 9 Jan 2026) | Apache-2.0 | Rust core, Python bindings; regex/FSM index | Outlines; SGLang option [S17] | — [S24] |
| lm-format-enforcer | — | — | Python | vLLM: deprecated in v0.33.0, removed in v0.35.0 [S11] | Python-style regex differs from others [S11] |

- vLLM: backend `auto` by default; `xgrammar` and `guidance` named; request via `response_format: {type: json_schema}` or `structured_outputs` (`choice`, `regex`, `json`, `grammar`, `structural_tag`) in `extra_body`. Old `guided_*` fields removed in v0.12.0 [S11].
- SGLang: `--grammar-backend` = `xgrammar` | `outlines` | `llguidance` | `none` [S17].
- llama.cpp: its own GBNF grammars plus `json_schema` [S19]; llguidance as an option [S23].
- **Cost is on the CPU.** NVIDIA: grammar backends "are implemented on CPU, so the grammar computation introduces significant CPU overhead"; the fix is to launch the forward pass first and compute the token mask on CPU in parallel, then apply it before sampling [S29].
- **C++ use is proven.** NVIDIA's TensorRT-Edge-LLM has a C++ `GuidedDecoder` backed by XGrammar, with one matcher per batch slot; a bad grammar fails only its own request [S30]. (TensorRT-LLM itself drives grammar from Python [S29].)

### F7. Tool calling
- Tool calling is two pieces of model-specific work: (1) render tools into the prompt with the model's **Jinja chat template**; (2) **parse** the model's output back into `tool_calls`. Each model family has its own output format.
- llama.cpp: enabled with `--jinja`; "native" handlers for Llama 3.x, Qwen 2.5, Hermes 2/3, Mistral Nemo, Functionary, Command R7B, DeepSeek R1 (WIP), GPT-OSS (Harmony); a "generic" fallback that uses more tokens; `parallel_tool_calls` off by default; warns that heavy KV quantization hurts tool calling [S20] (checked 2026-11-24). The Jinja engine is not named on that page (minja is referenced in tests): **unverified**.
- SGLang: `--tool-call-parser` (incl. `auto`, `llama3`, `mistral`, `qwen`, `qwen3_coder`, `gpt-oss`) and `--reasoning-parser` (`deepseek-r1`, `qwen3`, `gpt-oss`, …) [S17].
- vLLM's Rust front end has its own `vllm-chat` crate for templates, reasoning and tool parsing [S13]. So even vLLM re-implemented this outside Python.
- Grammar engines help here too: constrain the arguments to the tool's JSON Schema once the model starts a call (XGrammar's "structural tag", vLLM's `structural_tag` [S11]).
- Rust Jinja engine: `minijinja` 3.1.0 (crates.io, 7 Nov 2026) [S26]. A C++ Jinja subset is needed if the server is C++ (risk R-3 below).

### F8. Auth, rate limiting, validation
- **API keys:** All three engines offer a static Bearer key (`--api-key`) [S10], [S17], [S19]. llama.cpp accepts a list or a key file [S19]. SGLang adds a separate **admin key** for weight updates, LoRA, profiling and pause, returning 403 when unset [S17].
- **A cautionary example:** vLLM's `--api-key` protects only `/v1`, `/v2`, `/inference` and `/cohere` routes. `/invocations`, `/pause`, `/abort_requests`, `/metrics`, `/tokenize` and others stay open. The docs say "Do not rely exclusively on `--api-key`" and recommend a reverse proxy for allowlisting, auth, rate limiting and logging [S10] (checked 2026-11-24). Lesson: protect by default and list the exceptions, not the other way round.
- **Built-in limits worth copying** [S10]: a cap on `n` (`VLLM_MAX_N_SEQUENCES`, default 16384, with 64–128 suggested for public use), caps on stop strings and stop token ids, media download/decode size limits.
- **Rate limiting:** none of the engines ship per-key quotas; vLLM points to the proxy [S10]. The OpenAI convention for when we do: HTTP 429, `rate_limit_error`, `Retry-After`, and `x-ratelimit-{limit,remaining,reset}-{requests,tokens}` headers; 503 `server_is_overloaded` for overload [S5] (checked 2026-11-24).
- **Overload is not the same as rate limiting.** Rate limits are a fairness policy per key. Overload protection is admission control: a bounded queue, KV-cache-aware admission, and fast `429`/`503` when full. The second matters more for a single-GPU engine and belongs with domains 6 and 11.

### F9. Server libraries and their trade-offs
Versions from [S25], [S26] (checked 2026-11-24). GitHub release tags for the C++ libraries could not be read (API rate limit): **versions unverified**.

| Language | Library | Licence | Model | Notes |
|---|---|---|---|---|
| C++ | **cpp-httplib** (used by llama.cpp) | MIT | **Blocking** I/O; thread pool of max(8, cores−1), grows to 4×; a connection holds a thread for its whole life (incl. keep-alive and WebSocket); experimental keep-alive parking | Header-only. **HTTP/1.1 only**. `set_chunked_content_provider()` for streaming. Officially supports only the latest Visual Studio on Windows; MinGW/MSYS2 not supported. Recommends a reverse proxy for untrusted clients [S27] |
| C++ | **Drogon** | MIT | Non-blocking, epoll/kqueue; callback-based async | Linux, macOS, Windows, BSD; HTTP/1.0/1.1 (no HTTP/2 listed); brings trantor, OpenSSL, Brotli, DB clients [S28]. Windows I/O backend not stated |
| C++ | Boost.Beast / uWebSockets | — | Async | Not researched here: **unverified** |
| Python | FastAPI 0.165.0 + uvicorn 0.54.0 (or granian 2.8.9); sse-starlette 3.7.1 | MIT / BSD-3 | asyncio | Fastest to write; pydantic models for the OpenAI schema; Python on the serving path |
| Rust | axum 0.8.9, hyper 1.12.0, tonic 0.14.9 (gRPC) | MIT | tokio async | What vLLM's new front end uses [S13]; a third language next to C++ and CUDA |
| Python client | `openai` 3.58.0 (23 Nov 2026) | Apache-2.0 | — | Works with any compatible server via `base_url`; this is the "Python SDK" users expect |
| gRPC (Python) | grpcio 1.85.3 | Apache-2.0 | — | Only if a gRPC API is added |

Practical meaning of cpp-httplib's model: every open SSE stream ties up one thread. With a pool that grows to 4× its base, a 6-core box gets about 32 threads (estimate from the documented formula). That is fine for tinyserve's target of tens of streams, but it is a hard ceiling to document and to load-test. The HTTP layer should therefore sit behind a small interface so it can be swapped for an async library later.

### F10. Process model evidence (feeds R9)
- vLLM splits the API server and the engine into separate processes over ZMQ [S12]. But `EngineDeadError` is documented as "Raised when the EngineCore dies. Unrecoverable." A separate `EngineGenerateError` is recoverable [S15].
- A vLLM forum report says the parent could miss a dead engine child entirely, so an external supervisor is the practical guard [S16]. This is secondary and may be fixed in newer versions; **unverified for v0.34**. v0.33.0 added a watchdog that dumps stack traces from stuck processes [S9].
- llama.cpp runs one process [S19]. SGLang's gateway adds circuit breakers and retries *across* workers [S18].
- Lesson: a process split pays off only with a supervisor that restarts the engine, plus a front end that answers `503` meanwhile and fails in-flight streams cleanly. Without that, "restart the whole container" (Docker `restart`, Kubernetes liveness probe) gives the same result for much less code.

## Options

### Option set A: the serving layer's language and placement (R1, API slice)
| # | Option | Effort | Performance at tinyserve scale | Portability (Win/Linux/Docker) | Learning / portfolio value | Main risk |
|---|---|---|---|---|---|---|
| A1 | **C++ HTTP server in the engine binary** (cpp-httplib + nlohmann::json + a C++ Jinja subset), like llama.cpp | Medium–high: OpenAI schema, SSE, templates and tool parsers by hand | Best; no IPC, no GIL | One binary, no Python runtime; matches D6 | High: shows streaming, cancellation and backpressure end to end in one language | C++ chat templates and tool parsers are tedious; blocking HTTP lib caps streams |
| A2 | Python FastAPI server **in-process** with the C++ engine through bindings (pybind11/nanobind) | Low for the API; medium for bindings | Fine at low concurrency; GIL contention with the engine's callbacks (NVIDIA hit GIL deadlocks in similar code [S29]) | Python packaging on every OS; breaks "one binary" | Medium: common industry pattern, less depth | GIL and the engine share a process; a Python crash kills the engine |
| A3 | Python front end in a **separate process**, C++ engine process, IPC (ZMQ/gRPC/pipes) — the vLLM/SGLang pattern | High: two processes, a wire protocol, a supervisor | Fine; IPC adds well under a ms per message (estimate) | Two runtimes to ship | High (also covers R9) but heavy for v1 | Too much plumbing before the engine works |
| A4 | Rust front end (axum) + C++ engine — vLLM's new direction | High: a third language | Best of the multi-process options [S14] | Good | High and topical, but splits focus | Learning Rust *and* CUDA C++ at once |

### Option set B: transports and SDK (R8)
| # | Option | Effort | Value now | Verdict |
|---|---|---|---|---|
| B1 | HTTP/1.1 + JSON + SSE only | Low | Covers every OpenAI-compatible client | Baseline |
| B2 | B1 + public gRPC API | Medium (proto, codegen, a second API to version and secure; no auth by default, as vLLM notes [S10]) | No client asks for it | Defer; revisit as an internal protocol when the process split happens |
| B3 | B1 + WebSocket (Responses WebSocket mode) | Medium; needs stored state | Agent loops only [S4] | Defer to after a stateful Responses API, if ever |
| B4 | Own Python SDK | Medium, ongoing maintenance | Low: `openai` SDK already works via `base_url` | Skip; document the `openai` SDK; maybe a thin `tinyserve` package later for offline use and extensions |

### Option set C: process model of serving (R9)
| # | Option | Effort | Reliability | Verdict |
|---|---|---|---|---|
| C1 | One process, one engine thread, HTTP threads talking through a bounded queue and per-request output channels; fail fast on fatal errors; external restart | Low | Request-level errors isolated; engine crash = process restart (seconds plus model reload) | v1 |
| C2 | Front-end process + engine worker process + supervisor that restarts the worker; front end returns 503 while it reloads | High | Front end survives engine crashes; clean errors to clients | Reliability phase, if domain 11 confirms |
| C3 | Many engine replicas behind a router (SGLang gateway / Kubernetes) | External | Horizontal; circuit breakers [S18] | Out of scope; reuse existing routers |

### Option set D: structured output and tool calling
| # | Option | Verdict |
|---|---|---|
| D1 | Write an own grammar/FSM engine | Reject: mature, permissively licensed, fast libraries exist [S22], [S23] |
| D2 | **XGrammar** behind a `GrammarBackend` interface | C++ native, CMake build, Apache-2.0, default in vLLM/SGLang/TRT-LLM, proven from C++ [S30] |
| D3 | **llguidance** behind the same interface | MIT, C API, used by OpenAI and llama.cpp; adds a Rust toolchain to the build [S23] |
| D4 | No structured output | Reject for v1.x: JSON output and tools are what agent frameworks need |

## Recommendation

### R1 (API slice): **keep the serving layer in C++, in the same binary, for v1** — confidence **medium**
- Choose **A1**, with one firm design rule: the HTTP layer talks to the engine only through a narrow, versioned **"tokens in, token stream out" request API** (submit, stream, cancel, stats). Expose it as a C ABI so Python bindings (tests, offline use) and a later out-of-process front end (A3 or A4) are possible without touching the engine. vLLM's Rust crate split (`vllm-llm` token-in/token-out facade, `vllm-chat`, `vllm-server`) is the model to copy [S13].
- **Why not the brief's "Python API server first":**
  - The engine is C++ under D6. A Python server adds a binding layer, GIL issues and Python packaging on every OS. That undoes the "one binary" goal without a measurable speed gain at tinyserve's scale (F5).
  - The industry is moving front ends **out** of Python for overhead reasons [S14], [S18], [S21]. A from-scratch engine does not need to start where others are migrating away from.
  - llama.cpp proves that a C++ OpenAI-compatible server with tools, grammars and multimodal is workable [S19], [S20].
- **What the brief gets right, and the cost accepted:** Python is faster to write for the schema, Jinja templates and tool parsers. So keep v1's API surface small (chat + completions + models + health/ready/metrics), and add tool parsing family by family.
- **When to switch:** if R1 is settled as "hybrid" on other grounds (domains 1, 10 or the teardowns), use **A3** (a separate Python front-end process over IPC), **not A2** (in-process). A3 keeps a crash or GIL stall in Python away from the engine loop.
- **HTTP library:** cpp-httplib for v1 (llama.cpp uses it; header-only; Windows MSVC). Wrap it behind an interface, set an explicit limit on concurrent streams, and load-test that limit. Move to an async library (Drogon or similar) only if measurements show the thread-per-stream ceiling matters. Confidence: medium.

### R8: **HTTP/1.1 + JSON + SSE only in v1; no public gRPC, no WebSocket, no own SDK** — confidence **high** (gRPC deferral: medium)
- Every OpenAI-compatible client uses HTTP + SSE (F3). The "Python SDK" users expect is the official `openai` package pointed at `base_url`; make "the official `openai` Python and Node SDKs pass our tests" the requirement (already FR-A11 in the draft PRD).
- gRPC: only as an **internal** protocol when the process split (C2) or multi-replica routing happens. Then it doubles as an external option behind the network boundary, without auth (as vLLM's docs warn [S10]).
- WebSocket: only after a *stored* Responses API exists. The gain comes from server-side state, not from the socket [S4].
- Optional later: a tiny `tinyserve` Python package (offline generate through the C ABI, typed helpers for tinyserve extensions). That is a "Could", not an SDK project.

### R9: **one process in v1, built so it can split; supervisor-based worker restart later** — confidence **medium**
- **C1 now:**
  - HTTP threads parse, validate, apply the chat template and tokenize.
  - They push a request into a **bounded** admission queue. When it is full, reply 429/503 with `Retry-After`.
  - The single engine thread schedules and runs.
  - Tokens come back through per-request channels; a failed write (client gone) triggers cancel and frees KV blocks within one engine step (FR-A5).
- All messages crossing the queue are plain, serialisable structs, so C2 later means "put them on a socket" and not a redesign.
- **Fatal engine errors** (CUDA error, corrupt state) → set readiness false, fail in-flight streams with a final SSE error event, exit non-zero, and rely on Docker/systemd/Kubernetes restart. This is honest and cheap. vLLM's split-process design still treats engine death as unrecoverable [S15].
- **C2 later**, in the reliability phase, if domain 11 confirms the value: a supervisor that restarts the worker while the front end answers 503.

### Other recommendations
| Topic | Recommendation | Confidence |
|---|---|---|
| Chat Completions | First-class, v0.6 (as drafted). Accept array-form `content`, `max_completion_tokens` and `max_tokens`, `stream_options.include_usage`; reject `n>1` with 400 | High |
| Completions | Keep (v0.6): the simplest correctness and benchmark path | High |
| Responses API | Not in v1.0. Next after tools: a **stateless** subset following Open Responses (no `store`, `previous_response_id` → `previous_response_not_found`), with its acceptance tests as the definition of done | Medium |
| Structured outputs | `response_format: json_schema` and `json_object` in v1.x through a `GrammarBackend` interface; **XGrammar first** (C++/CMake native), llguidance as the second backend. Compute the mask on CPU while the GPU runs the forward pass [S29] | Medium (library choice: medium-low; both are good) |
| Tool calling | v1.x, after structured outputs. One model family first (Qwen2.5/Qwen3 Hermes-style `<tool_call>` JSON), `tool_choice` `auto`/`none`/`required`/named, streaming tool-call deltas; argument JSON constrained by the grammar backend | Medium |
| Multimodal | Accept the content-part array schema now; `image_url`/`input_audio` → 400 "not supported" until the multimodal phase (brief phase 5) | High |
| Auth | Optional keys (flag, env var, key file with several keys), `Authorization: Bearer`, constant-time compare, **every endpoint protected except `/health` and `/ready`**; `/metrics` protected or bound to a separate port; separate admin key for control endpoints (SGLang pattern [S17]) | High |
| Rate limiting | v1: admission control only (bounded queue, max concurrent streams, max tokens in flight) → 429/503 with `Retry-After`. Per-key token buckets (requests and tokens) with OpenAI-style `x-ratelimit-*` headers: v1.x "Could" | High (v1); medium (v1.x) |
| Validation | Strict types and ranges; caps on body size, prompt tokens, `max_tokens`, stop strings (count and length), `top_logprobs`, schema size and depth; unknown fields ignored but logged; OpenAI error envelope | High |
| TLS | Not in the binary in v1; document a reverse proxy (also what cpp-httplib recommends for untrusted clients [S27]) | Medium |

### Reuse / abstract / build
| Component | Decision | What exactly | Why |
|---|---|---|---|
| OpenAI API schema (chat, completions, models) | **Build** | Own request/response structs and SSE writer in C++ | Core of the project's surface; small; must be byte-exact; good learning |
| JSON parsing | **Reuse** | nlohmann::json (as llama.cpp); simdjson only if profiling demands | Mature; not a differentiator |
| HTTP server | **Reuse + abstract** | cpp-httplib behind an `HttpServer` interface | Proven in llama.cpp; swappable later |
| SSE streaming, cancellation on disconnect, backpressure | **Build** | Writer, per-request channel, cancel tokens, bounded queue | Where serving correctness and TTFT live; high learning value |
| Engine request API (token in / stream out, C ABI) | **Build** | Versioned interface between serving and runtime | The brief's key "separate serving and runtime" rule; enables R1/R9 changes later |
| Chat templates (Jinja) | **Reuse** | A C++ Jinja-subset library (llama.cpp's choice; to confirm in the llama.cpp teardown) | Templates ship with models; writing a Jinja engine is not the point |
| Tool-call output parsers | **Build (per family) + abstract** | `ToolParser` interface; Qwen/Hermes first | Model-specific; small per family; nothing reusable in C++ outside llama.cpp |
| Grammar / structured output | **Reuse + abstract** | `GrammarBackend` interface; XGrammar first, llguidance second | Mature, fast, permissive licences; own engine = months |
| Auth (static keys, admin key) | **Build** | Middleware, constant-time compare | Tiny; must cover all routes |
| Rate limiting | **Build (simple) / defer per-key** | Admission control now; token bucket later | Small; tied to the scheduler |
| TLS, per-tenant quotas, routing across replicas | **Reuse (external)** | Reverse proxy (nginx/Envoy), Kubernetes, existing routers | Not this engine's job |
| gRPC | **Defer** | Revisit with the process split | No client need now |
| Python SDK | **Skip (reuse `openai`)** | Compatibility tests against the `openai` SDK | Zero-maintenance path users already know |
| Responses API | **Defer, then build (stateless subset)** | Open Responses acceptance tests as the bar | Spec still moving [S9] |
| WebSocket | **Skip for now** | — | Needs stored state; niche [S4] |

## Impact on the PRD
Changes to [../../prd/api.md](../../prd/api.md) and related sections (proposals; the owner decides):

**Add**
- FR: accept array-form message `content` (text parts in v1; image/audio parts → 400 until multimodal). Must, v0.6.
- FR: accept `max_completion_tokens` (preferred) and `max_tokens` (deprecated alias). Must, v0.6.
- FR: `stream_options.include_usage` → final chunk with empty `choices` and `usage`, then `[DONE]`; ignore `include_obfuscation`. Must, v0.6.
- FR: a mid-stream engine failure ends the stream with an error event and closes it; never a silent hang. Must, v0.6.
- FR: bounded admission queue and a max-concurrent-streams limit; 429/503 with `Retry-After` when full. Must, v0.6 (link to scheduling and reliability).
- FR: API key protects **all** routes except `/health` and `/ready`; key file with several keys; separate admin key for any control endpoint. Must, v0.6.
- FR: the serving layer uses only the versioned engine request API (no direct calls into scheduler internals). Must, architecture.
- FR: structured outputs (`response_format` `json_object`/`json_schema`) through a `GrammarBackend` interface, XGrammar first. Should, v1.x.
- FR: tool calling for one model family, incl. streaming tool-call deltas and `tool_choice`. Should, v1.x.
- FR: `POST /v1/responses`, stateless subset, passing the Open Responses acceptance tests. Could, after tool calling (replaces FR-A10 "Later").

**Change**
- R8 → PRD: transports = HTTP/1.1 + JSON + SSE. gRPC: "Later, internal first". Python SDK: "official `openai` SDK compatibility" (FR-A11), not an own SDK.
- R1 → architecture: serving layer in C++ in the main binary; Python stays in `tools/` and optional bindings (pending R1's final settlement with domains 1 and 10).
- R9 → reliability: v1 = one process, fail fast, external restart. Worker-process split with a supervisor moves to the reliability phase as a "Should", pending domain 11.
- FR-A15 (per-key rate limit) stays "Could", with OpenAI-style `x-ratelimit-*` headers.

**Drop**
- Any plan for an own Python SDK or a public gRPC API in v1.

**Risks**
- **R-1:** cpp-httplib's thread-per-connection model caps concurrent SSE streams. Mitigation: explicit limit, load test at 1/10/50/100 streams (brief domain 14), and the HTTP interface allows a swap.
- **R-2:** OpenAI's API keeps changing (Responses events renamed in vLLM v0.32.0 [S9]; new stream options [S1]). Mitigation: pin a tested `openai` SDK version in CI and add fields deliberately.
- **R-3:** Chat-template fidelity in C++. A Jinja subset may fail on unusual templates, which breaks prompts silently. Mitigation: golden tests comparing rendered prompts with Hugging Face `apply_chat_template` for each supported model.
- **R-4:** Tool-call parsing is per model family and fragile. Mitigation: one family first, with tests built from real model outputs.
- **R-5:** Grammar CPU cost on a 6-core host can stall decode at high batch sizes. Mitigation: overlap the mask with the forward pass [S29] and measure TPOT with and without a grammar.
- **R-6:** If R1 lands on "hybrid", this note's A1 recommendation flips to A3. The engine request API keeps that cheap.

**Open questions for the owner**
1. Is "one binary, no Python at run time" still a hard goal (D6)? It is the main reason behind A1 over the brief's Python server.
2. Is the Responses API wanted for the portfolio story (agents) or is Chat Completions enough for v1.x?
3. Which model family should get tool calling first (Qwen is the suggestion, since it is already in the model plan)?
4. Is a reverse proxy acceptable as the TLS and per-tenant quota answer, or should the binary terminate TLS itself?

**Unverified items in this note**
- vLLM gRPC history (v0.14.0 entrypoint, v0.18.0 `--grpc` flag) is from release-note summaries, not read at source.
- SGLang gateway gRPC details (tokenizer and parsers in the Rust gateway) are from a search summary of its docs; the fetched docs page did not cover them.
- Open Responses' move to the Agentic AI Foundation.
- llama.cpp's Responses route coverage and the name of its Jinja engine.
- Latest release tags of cpp-httplib, Drogon and gRPC C++ (GitHub API rate-limited); Boost.Beast and uWebSockets not checked.
- Whether vLLM's "engine child dies unnoticed" report still applies to v0.34.
- The estimate that a Python front end costs only milliseconds of TTFT at tinyserve's scale, and the IPC-cost estimate, are reasoned, not measured.
