# 9. API

**Status:** 🟢 v1.0 draft, 2026-11-24, updated 2026-11-26 (v1.1, D22), accepted pending owner review · **Built from:** [api-and-serving](../research/domains/api-and-serving.md), [recommended-stack §1, §2, §12](../research/recommended-stack.md), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [model-architectures](../research/domains/model-architectures.md), [D16, D17, D18](../decisions.md), [ADR-0011](../adr/0011-openai-compatible-http-api.md), [ADR-0012](../adr/0012-staged-process-model.md), [ADR-0013](../adr/0013-configuration-flags-env-yaml.md), [ADR-0020](../adr/0020-security-model.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md), [NFRs](../nfr.md), [architecture §4.1, §4.2, §5](../design-history/architecture.md)

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md). v0.1.0 ships `/v1/chat/completions`, `/v1/completions` (with SSE), `/v1/models`, `/health`, `/ready` and `/metrics`; see [user-guide/api.md](../user-guide/api.md).

This section says what a client can call and what it gets back: the HTTP endpoints, the request
fields, the streaming format, the error rules, auth, limits and the `ulie` command line. It owns
the **FR-A** IDs.

## In one paragraph

ULIE speaks the OpenAI HTTP API, and nothing else in public. Any OpenAI client works by changing
its `base_url`. There is no ULIE SDK: the official `openai` SDK is the SDK, and our tests use it
([D16](../decisions.md), [ADR-0011](../adr/0011-openai-compatible-http-api.md)). Transport is
HTTP/1.1 with JSON bodies, and Server-Sent Events (SSE) for streaming. The server is C++ in the
same `ulie` binary as the engine, built on cpp-httplib and nlohmann::json
([api-and-serving](../research/domains/api-and-serving.md) F3, F9).

## What this section owns, and what it does not

| Topic | Owner |
|---|---|
| Endpoints, request fields, response shapes, SSE format, CLI commands | **This section (FR-A)** |
| What sampling does (temperature, top-p, seed, penalties, stop) | [Section 8](functional-requirements.md) (FR-D) |
| Scheduling, admission order, preemption | [Section 8](functional-requirements.md) (FR-S) |
| Which models load and how | [Section 7](model-support.md) (FR-M) |
| Error codes and HTTP statuses, failure table | [nfr.md §5](../nfr.md) (NFR-R18 to NFR-R22) |
| Auth rules, input limits, secrets | [nfr.md §2](../nfr.md) (NFR-S12 to NFR-S24) |
| Connection model and size limits | [nfr.md §6](../nfr.md) (NFR-SC13, NFR-SC14, NFR-SC16 to NFR-SC22) |
| `/health`, `/ready`, `/metrics` behaviour | [nfr.md §4](../nfr.md) (NFR-M01, NFR-M09 to NFR-M11) |
| Request ID, logs | [nfr.md §3](../nfr.md) (NFR-LG08 to NFR-LG16) |
| Latency and throughput targets | [nfr.md §1](../nfr.md) (NFR-P) |

Where an NFR already states a rule, this section points to it and does not repeat it.

## Milestones used here

As defined in [nfr.md](../nfr.md#milestones):

| Milestone | Meaning for the API |
|---|---|
| M1 | CPU foundations. The CLI (`ulie generate`, `ulie info`, `ulie bench`) and the config system exist. No HTTP server yet |
| M2 | First HTTP server: chat, completions, streaming, auth, limits, errors. CUDA on a T4 |
| M3 | Serving core: admission control, deadlines, drain, load-test gates, Docker images |
| M4 | More models and formats; API features that quality checks need (prompt logprobs) |
| M5 | v1.0: worker mode, release hardening |
| after v1.0 | Structured outputs, tool calling, Responses API |

---

## 9.1 Transport and compatibility

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-A01 | The public API is OpenAI-compatible HTTP/1.1 with JSON bodies and SSE for streaming. There is no other public transport: no public gRPC, no WebSocket, no HTTP/2 in the binary | Must | Design review; route-table test lists every route and its transport | M2 | [D16](../decisions.md), [ADR-0011](../adr/0011-openai-compatible-http-api.md), [api-and-serving](../research/domains/api-and-serving.md) F3 |
| FR-A02 | The official `openai` Python SDK (version pinned in CI) works against ULIE by setting `base_url`, for chat and completions, streaming and not, including the usage chunk and error classes. ULIE ships no SDK of its own | Must | SDK compatibility test suite in CPU CI with a small model (Qwen3-0.6B) | M2 | [ADR-0011](../adr/0011-openai-compatible-http-api.md), [api-and-serving](../research/domains/api-and-serving.md) R8 |
| FR-A03 | The official `openai` Node SDK passes the same core tests (one streaming and one non-streaming call per endpoint) | Should | Small Node test job in CPU CI | M3 | [api-and-serving](../research/domains/api-and-serving.md) R8 |
| FR-A04 | The HTTP layer sits behind ULIE's own `HttpServer` interface, and talks to the engine only through the versioned engine request API (submit, stream, cancel, stats) over `EngineChannel`. No handler calls scheduler or KV internals | Must | Code review; handler tests run against a fake engine channel. (Rules owned by NFR-SC16 and NFR-R23; listed here because the API depends on them) | M2 | [ADR-0011](../adr/0011-openai-compatible-http-api.md), [ADR-0012](../adr/0012-staged-process-model.md), [api-and-serving](../research/domains/api-and-serving.md) R1 |
| FR-A05 | The HTTP API is versioned by OpenAI's `/v1` prefix. ULIE extensions (fields OpenAI does not define) are documented in one table, never change the meaning of a standard field, and follow the deprecation rule warn → off by default → removed | Must | Docs review; a schema snapshot test fails when a field changes without a changelog entry | M2 | [recommended-stack §12](../research/recommended-stack.md) "Releases", [api-and-serving](../research/domains/api-and-serving.md) R-2 |

**Why no gRPC or WebSocket.** Every public client path is HTTP + SSE. gRPC only appears *inside*
multi-process systems, and vLLM's gRPC port "has no authentication". WebSocket only helps
stateful Responses agent loops ([api-and-serving](../research/domains/api-and-serving.md) F3).
The internal transport for worker mode is libzmq or own framing (gRPC is one option), decided at M5 ([ADR-0012](../adr/0012-staged-process-model.md), [section 11](reliability.md)).

---

## 9.2 Endpoints

| Method and path | Purpose | Auth | Priority | First milestone |
|---|---|---|---|---|
| `POST /v1/chat/completions` | Chat, streaming and not | API key | Must | M2 |
| `POST /v1/completions` | Raw prompt completion, with logprobs. The simplest path to test sampling against Hugging Face, and what lm-eval needs | API key | Must | M2 |
| `GET /v1/models` | Lists the one served model and its effective settings | API key | Must | M2 |
| `GET /health` | Liveness (NFR-M09) | None | Must | M2 |
| `GET /ready` | Readiness (NFR-M10) | None | Must | M2 |
| `GET /metrics` | Prometheus text format (NFR-M01) | API key | Must | M2 |
| `POST /tokenize`, `POST /detokenize` | Turn text into token IDs and back with the served tokenizer; useful for clients that count tokens and for debugging | API key | Could | M3 |
| `/admin/*` | Control routes (for example abort or drain). None is required for v1; any that is added lives under this prefix | Admin key | Could | M3 |
| `POST /v1/responses` | OpenAI Responses API, stateless subset | API key | Later | after v1.0 |
| `POST /v1/embeddings` | Embeddings | n/a | Won't | n/a |

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-A06 | `POST /v1/chat/completions` serves chat requests, streaming and not, with the fields in 9.3 and the response shapes in 9.4 | Must | API tests with the `openai` SDK; golden-file tests of JSON and SSE output | M2 | [api-and-serving](../research/domains/api-and-serving.md) F1, [recommended-stack §1](../research/recommended-stack.md) |
| FR-A07 | `POST /v1/completions` serves raw prompts, streaming and not. `prompt` is a string or an array of token IDs. An array of several prompts gets 400 until FR-A26 lands | Must | API tests; greedy output matches `ulie generate` for the same prompt and seed | M2 | [api-and-serving](../research/domains/api-and-serving.md) F1 ("legacy completions"), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| FR-A08 | `GET /v1/models` returns the OpenAI list object with one entry: `id` (the served name), `object: "model"`, `created`, `owned_by: "ulie"`. A `ulie` extension object adds: source (`repo@commit` or path), architecture, format, effective backend, device, weight dtype, KV dtype, quant format and max context. The effective values are the ones NFR-R15 requires | Must | API test compares the fields with the `model_loaded` log line (NFR-LG18) | M2 | [ADR-0005](../adr/0005-backend-abstraction.md), [nfr.md](../nfr.md) NFR-R15 |
| FR-A09 | The served model name defaults to the model's repo id (or folder name) and can be set with `--served-model-name`. A request's `model` must equal that name; any other value gets 404 `model_not_found`. An omitted `model` means the served model | Must | API tests: right name, wrong name (404), omitted | M2 | [api-and-serving](../research/domains/api-and-serving.md) F1; error table in [nfr.md §5](../nfr.md) |
| FR-A10 | `/health`, `/ready` and `/metrics` exist from the first server build. Their behaviour is owned by NFR-M01, NFR-M09, NFR-M10 and NFR-M11 | Must | The tests named in those NFRs | M2 | [ADR-0011](../adr/0011-openai-compatible-http-api.md), [nfr.md §4](../nfr.md) |
| FR-A11 | `POST /tokenize` takes `{"prompt": string}` or `{"messages": [...]}` (chat template applied) and returns `{"tokens": [...], "count": n}`. `POST /detokenize` takes `{"tokens": [...]}` and returns `{"prompt": string}`. Both follow the same auth and limits as the generation routes | Could | API tests; round trip text → tokens → text on the golden prompt set | M3 | vLLM and llama.cpp expose these ([api-and-serving](../research/domains/api-and-serving.md) F4, F8) |
| FR-A12 | Every route is registered in one route table that names its auth class: public (`/health`, `/ready` only), API key, or admin key. A route with no class fails the build's route-table test | Must | Route-table test (the same test as NFR-S13) | M2 | [api-and-serving](../research/domains/api-and-serving.md) F8, [ADR-0020](../adr/0020-security-model.md) |
| FR-A13 | `POST /v1/responses`: a stateless subset of the Responses API that passes the Open Responses acceptance tests. No `store`; a `previous_response_id` gets `previous_response_not_found`. Built after tool calling | Later | Open Responses acceptance tests | after v1.0 | [api-and-serving](../research/domains/api-and-serving.md) F2, "Other recommendations"; [recommended-stack §1](../research/recommended-stack.md) |
| FR-A14 | Embeddings, rerank, audio, images and Anthropic-style routes are not served. They return 404 like any unknown path | Won't | Route-table test | n/a | Scope: generation engine only ([recommended-stack](../research/recommended-stack.md) "Plain-English summary") |

---

## 9.3 Request fields

### Chat and completions fields

"Status" says what ULIE does with the field. A field marked **400** is accepted by the parser but
rejected with a clear message until the feature exists. What each sampling field *does* is owned
by section 8 (FR-D).

| Field | Endpoint | Status | Notes |
|---|---|---|---|
| `model` | both | Must, M2 | See FR-A09 |
| `messages` | chat | Must, M2 | Roles `system`, `developer` (treated as `system`), `user`, `assistant`. `content` is a string **or** an array of parts (FR-A15) |
| `prompt` | completions | Must, M2 | String or array of token IDs (FR-A07) |
| `max_completion_tokens` | chat | Must, M2 | Preferred name |
| `max_tokens` | both | Must, M2 | Deprecated alias on chat; if both are set, `max_completion_tokens` wins. Default: what is left of the context |
| `temperature`, `top_p` | both | Must, M2 | OpenAI ranges (`temperature` 0 to 2, `top_p` 0 to 1); out of range gets 400 |
| `top_k`, `min_p`, `repetition_penalty` | both | Must (`top_k`), Should (others), M2 | ULIE extensions, same names vLLM accepts |
| `presence_penalty`, `frequency_penalty` | both | Should, M2 (FR-D09) | Range -2 to 2 |
| `seed` | both | Must, M2 | Same seed + same settings + batch 1 gives the same output (FR-D owns the guarantee) |
| `stop` | both | Must, M2 | String or array; count and length capped (NFR-S19) |
| `stream` | both | Must, M2 | SSE, see 9.4 |
| `stream_options.include_usage` | both | Must, M2 | Final usage chunk, see FR-A20 |
| `stream_options.include_obfuscation` | both | Accepted, no effect | Explicit decision: ULIE adds no padding |
| `n` | both | Must `n=1` at M2; Must `n>1` at M3 | Until FR-A26 lands, `n>1` gets 400. After, capped by NFR-S19 (`max-n`, default 8). With `use_beam_search`, `n` is the beam width under the same cap |
| `use_beam_search`, `length_penalty` | both | Should, M4 (FR-S20) | ULIE extensions, same names vLLM uses. `n` choices are the `n` best beams. `stream: true`, `temperature` > 0 or `logprobs` with beam search get 400 naming the field. `length_penalty` default 1.0 |
| `logprobs`, `top_logprobs` | chat | Should, M3 | `top_logprobs` 0 to 20 (NFR-S19) |
| `logprobs` (integer) | completions | Must, M2 | Needed by lm-eval and quality checks (FR-A22) |
| `echo` | completions | Should, M4 | Returns prompt logprobs; needed by lm-eval loglikelihood tasks (FR-A23) |
| `chat_template_kwargs` | chat | Must, M2 | Allow-list only. v1 allows `enable_thinking` (bool). Other keys get 400 (FR-A17) |
| `user`, `safety_identifier`, `metadata` | both | Accepted, not used | Logged by name only at `debug` (NFR-LG13) |
| `reasoning_effort` | chat | Accepted, no effect | For later reasoning controls |
| `response_format` | chat | 400 until FR-A27 | `{"type":"text"}` is accepted and is the default |
| `tools`, `tool_choice`, `parallel_tool_calls` | chat | 400 until FR-A28 | `tool_choice: "none"` with no `tools` is accepted |
| `functions`, `function_call` | chat | 400 | Deprecated by OpenAI; not planned |
| `logit_bias` | both | Could, M4 (FR-D14) | Token IDs checked against `vocab_size` (NFR-S19) |
| `best_of`, `suffix` | completions | 400 | Not planned |
| `chat_template`, `code_revision`, `revision`, `trust_remote_code` | both | 400 always | Deny-list, see FR-A18 |
| Any other unknown field | both | Ignored | Logged by name at `debug` (NFR-LG13) |

### Requirements

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-A15 | Message `content` may be a string or an array of parts. Text parts are joined in order. `image_url`, `input_audio` and `file` parts get 400 `unsupported_content` until multimodal support exists | Must | API tests: string form and array form give identical prompts; an image part gets 400 | M2 | [api-and-serving](../research/domains/api-and-serving.md) F1, "Multimodal" row |
| FR-A16 | Every field is type-checked and range-checked before the request reaches the engine. A wrong type or out-of-range value gets 400 `invalid_parameter` with `param` set to the field name | Must | One negative test per field in the table above; request-JSON fuzz target (NFR-S04) | M2 | [api-and-serving](../research/domains/api-and-serving.md) "Validation" row, [ADR-0020](../adr/0020-security-model.md) |
| FR-A17 | `chat_template_kwargs` passes only allow-listed keys to the chat template. v1 allows `enable_thinking`, so Qwen3's thinking switch works per request | Must | API test: Qwen3-0.6B with `enable_thinking: false` produces no `<think>` block; an unknown key gets 400 | M2 | [model-architectures](../research/domains/model-architectures.md) "Reasoning models" |
| FR-A18 | Fields that could select code, a model revision or a template are always rejected with 400, even though other unknown fields are ignored: `chat_template`, `code_revision`, `revision`, `trust_remote_code`. A request-supplied template is accepted only when the operator turns on the config key named in NFR-S08 | Must | API tests for each field, with the config key off and on | M2 | [nfr.md](../nfr.md) NFR-S02, NFR-S08; [ADR-0020](../adr/0020-security-model.md) |
| FR-A19 | Unknown fields that are not on the deny-list are ignored, so newer clients keep working. They are logged by name only (NFR-LG13) | Must | API test with an unknown field: 200 and a `debug` log line | M2 | [api-and-serving](../research/domains/api-and-serving.md) "Validation" row |

**Note on unknown fields.** The research says "unknown fields ignored but logged", while NFR-S02
says fields like `code_revision` are rejected. FR-A18 and FR-A19 together keep both: a short
deny-list is rejected, everything else is ignored.

---

## 9.4 Responses and SSE streaming

### Non-streaming responses

The standard OpenAI objects: `id`, `object` (`chat.completion` or `text_completion`), `created`,
`model`, `choices[]` and `usage`. Each choice has `index`, `message` (chat) or `text`
(completions), `finish_reason` and, when asked, `logprobs`. `usage` has `prompt_tokens`,
`completion_tokens`, `total_tokens` and `prompt_tokens_details.cached_tokens`.

### Streaming responses

`Content-Type: text/event-stream`. One event is one `data:` line and a blank line. A streamed chat
looks like this:

```text
data: {"id":"chatcmpl-1f3a","object":"chat.completion.chunk","created":1795000000,"model":"Qwen/Qwen3-0.6B","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}

data: {"id":"chatcmpl-1f3a","object":"chat.completion.chunk","created":1795000000,"model":"Qwen/Qwen3-0.6B","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}

data: {"id":"chatcmpl-1f3a","object":"chat.completion.chunk","created":1795000000,"model":"Qwen/Qwen3-0.6B","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: {"id":"chatcmpl-1f3a","object":"chat.completion.chunk","created":1795000000,"model":"Qwen/Qwen3-0.6B","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":1,"total_tokens":13}}

data: [DONE]

```

The usage chunk (with an empty `choices` array) appears only when
`stream_options.include_usage` is true ([api-and-serving](../research/domains/api-and-serving.md) F1).

### Requirements

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-A20 | SSE output is byte-compatible with what OpenAI clients parse: `data:` lines; first chunk carries `role`; last content chunk carries `finish_reason`; with `include_usage`, a final chunk with empty `choices` and `usage`; then `data: [DONE]` | Must | Golden-file SSE tests; `openai` SDK streaming test reads `usage` | M2 | [api-and-serving](../research/domains/api-and-serving.md) F1, [ADR-0011](../adr/0011-openai-compatible-http-api.md) "How we check it" |
| FR-A21 | Each token's text is flushed to the socket as soon as the detokenizer releases it. There is no output buffering beyond the stop-string hold-back. Response headers are sent with the first chunk, not before admission | Must | Client-side TTFT (pinned `vllm bench serve`) within one decode step of the engine's own TTFT at concurrency 1 | M2 | [architecture §5](../design-history/architecture.md) steps 13-14, [api-and-serving](../research/domains/api-and-serving.md) F1 |
| FR-A22 | `/v1/completions` with `logprobs: k` returns `tokens`, `token_logprobs`, `top_logprobs` and `text_offset` per generated token, in OpenAI's legacy format. `k` is capped at 20 (NFR-S19) | Must | API test vs Hugging Face logprobs on the golden prompts (tolerance as in [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md)) | M2 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) "Impact on the PRD", [recommended-stack §1](../research/recommended-stack.md) |
| FR-A23 | `/v1/completions` with `echo: true` and `logprobs` returns the prompt tokens with their logprobs (`max_tokens: 0` allowed), so lm-eval loglikelihood tasks can run through the server. The exact lm-eval request shape is unverified and is checked when this is built | Should | lm-eval `local-completions` runs one loglikelihood task (for example a small MMLU subset) end to end | M4 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) (lm-eval row) and "Impact on the PRD" |
| FR-A24 | Chat `logprobs: true` with `top_logprobs` returns the OpenAI chat logprobs object, streaming and not | Should | API tests; SDK parses the object | M3 | [api-and-serving](../research/domains/api-and-serving.md) F1 |
| FR-A25 | For reasoning models, text inside `<think>…</think>` goes to `message.reasoning_content` (and `delta.reasoning_content` when streaming), and the rest to `content`. A streaming splitter handles tags split across tokens. A server flag turns the split off | Must | Golden tests with Qwen3-0.6B and DeepSeek-R1-Distill-Qwen-1.5B outputs, including a tag split across two tokens | M2 (Qwen3), M4 (R1-Distill) | [model-architectures](../research/domains/model-architectures.md), [architecture §4.1](../design-history/architecture.md), [recommended-stack §1](../research/recommended-stack.md) |
| FR-A26 | `n>1` returns `n` choices that share the prompt's KV blocks (copy-on-write, FR-K19; one sequence group, FR-S19), streamed with their `index`. Capped by NFR-S19. Batched `prompt` arrays on `/v1/completions` use the same path. Raised to Must by the 2026-11-26 amendment | Must | API test: `n=4` gives 4 choices, prompt prefilled once (metric shows one prefill) | M3 | [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md) (block sharing for parallel samples), [nfr.md](../nfr.md) NFR-S19 |
| FR-A27 | Structured outputs: `response_format` `json_object` and `json_schema` through a `GrammarBackend` interface, XGrammar first, llguidance second. The token mask is computed on the CPU while the GPU runs the forward pass | Later | Schema-conformance tests; TPOT with and without a grammar is reported | after v1.0 | [api-and-serving](../research/domains/api-and-serving.md) F6 and option set D; [recommended-stack §1](../research/recommended-stack.md) |
| FR-A28 | Tool calling for one model family first (Qwen/Hermes style `<tool_call>` JSON): `tools`, `tool_choice` (`none`, `auto`, `required`, named), streamed tool-call deltas, arguments constrained by the grammar backend. Built after FR-A27 | Later | Tests built from real model outputs; `openai` SDK tool-call test | after v1.0 | [api-and-serving](../research/domains/api-and-serving.md) F7; [recommended-stack §1](../research/recommended-stack.md) |
| FR-A29 | Every response carries the `X-Request-Id` header, and the same id is the response `id` (NFR-LG08 owns the rule) | Must | Integration test in NFR-LG08 | M2 | [observability](../research/domains/observability.md), [nfr.md](../nfr.md) NFR-LG08 |

`finish_reason` values: `stop` (end-of-sequence token or stop string), `length` (`max_tokens` or
context limit), and the timeout ending for a stream that already sent tokens, which NFR-R22 leaves open (see [open points](#911-open-points-for-owner-review)). Client disconnects have no
`finish_reason` because nobody is listening; they are logged as `abort` (NFR-LG10).

---

## 9.5 Errors

The error rules are owned by [nfr.md §5](../nfr.md) ("Error schema and HTTP codes", NFR-R18 to
NFR-R22). In short: every error is JSON in the OpenAI envelope
`{"error": {"message", "type", "param", "code"}}`. Queue full is **503**
`server_is_overloaded` with `Retry-After`. **429** is kept for per-key rate limits only, which are
after v1.0. Once a stream has started (status 200 already sent), a failure ends it with a final
SSE `error` event and the connection closes.

This section adds only the API-specific parts:

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-A30 | Each documented error case maps to the `openai` SDK's matching exception class (`BadRequestError`, `AuthenticationError`, `PermissionDeniedError`, `NotFoundError`, `InternalServerError`, `APIStatusError` for 503/504) | Must | SDK test per row of the NFR error table | M2 | [api-and-serving F1](../research/domains/api-and-serving.md), [reliability](../research/domains/reliability.md), [nfr.md](../nfr.md) NFR-R18 |
| FR-A31 | Error `message` text is short, names the field and the limit (for example "max_tokens 9000 + prompt 200 exceeds max context 8192"), and never echoes prompt text or keys | Must | API tests read the message; canary test as in NFR-LG14 | M2 | [nfr.md](../nfr.md) NFR-S15, NFR-LG14; [api-and-serving](../research/domains/api-and-serving.md) "Validation" row |
| FR-A32 | Errors for unknown paths (404) and wrong methods (405) also use the JSON envelope, not cpp-httplib's default HTML | Must | API test for both | M2 | [api-and-serving F1](../research/domains/api-and-serving.md), [reliability](../research/domains/reliability.md), [nfr.md](../nfr.md) NFR-R18 |
| FR-A33 | The API docs warn that the `openai` SDK retries 429 and 5xx twice by default, so one prompt may be generated more than once (the server never retries, NFR-R20) | Must | Docs review | M2 | [nfr.md](../nfr.md) NFR-R20, [reliability](../research/domains/reliability.md) F6 |

---

## 9.6 Auth and network exposure

Owned by [nfr.md §2](../nfr.md). Summary for API users:

| Rule | Owner |
|---|---|
| Binds to `127.0.0.1` by default; another host must be set on purpose, with a warning if no key is set | NFR-S12 |
| `Authorization: Bearer <key>`; keys from env (`ULIE_API_KEY`) or a key file (`--api-key-file`) with one or more keys; constant-time compare | NFR-S13, NFR-S24 |
| With keys set, every route except `/health` and `/ready` needs a key, including `/metrics`, `/v1/models` and `/tokenize` | NFR-S13, FR-A12 |
| Separate admin key for `/admin/*`; no admin key configured means 403 | NFR-S14 |
| Auth failures: 401/403 in the OpenAI envelope, no key echoed | NFR-S15 |
| TLS at a reverse proxy (tested nginx example); built-in TLS is a Could | NFR-S16, NFR-S17 |
| Per-key quotas with `x-ratelimit-*` headers | NFR-S18 (Could, after v1.0) |
| Key rotation: edit the key file and restart; there is no live reload (DP-56, NG-29) | DP-56 |

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-A34 | With no keys configured, all routes are open and the start-up log says so at `warn`. This is the local-laptop default | Must | Start-up log test | M2 | [security-and-supply-chain](../research/domains/security-and-supply-chain.md), [ADR-0020](../adr/0020-security-model.md), [nfr.md](../nfr.md) NFR-S12 |
| FR-A35 | A key passed as a plain flag (for example `--api-key abc`) or as a plain YAML value is refused at start-up with a message that names the env var and the file flag | Must | Config test (shared with NFR-S24) | M2 | [D18](../decisions.md), [ADR-0013](../adr/0013-configuration-flags-env-yaml.md), [nfr.md](../nfr.md) NFR-S24 |

---

## 9.7 Limits and admission

All limits are config keys with safe defaults ([D18](../decisions.md)). The rules and their tests
are owned by the NFRs below; this table is the user's map of them.

| Limit | Config key (flag) | Over the limit | Owner |
|---|---|---|---|
| Body size (proposed default 8 MiB) | `max-body-bytes` | 413 `request_too_large` | NFR-SC14 |
| Prompt + output longer than max context, or can never fit in the KV pool | `max-model-len` | 400 `context_length_exceeded` before queueing | NFR-SC12, NFR-SC13 |
| Prompt tokens, `max_tokens`, `n`, `top_logprobs`, stop strings (count and length), message count, token IDs `< vocab_size` | `max-prompt-tokens`, `max-output-tokens`, `max-n`, `max-stop-strings`, `max-stop-len`, `max-messages` | 400 naming the limit | NFR-S19 |
| Concurrent connections and streams, thread pool | `max-connections`, `http-threads` | New connection refused or closed within 1 s | NFR-SC17, NFR-SC18 |
| Header, body, idle and slow-client timeouts | `http.*-timeout-s` (for example `http.header-timeout-s`) | Connection closed | NFR-S20, NFR-SC19 |
| Per-request deadline | `request-timeout-s` | 504, or a timeout ending if tokens were sent | NFR-R08, NFR-R22 |
| Wait queue (request count and queued prompt tokens) | `max-queued-requests`, `max-queued-tokens` | 503 `server_is_overloaded` + `Retry-After` | NFR-R10, NFR-R21 |
| Chat-template render steps, output size and time | `template.max-*` (for example `template.max-steps`) | 4xx; server keeps running | NFR-S07 |

The key names above are proposals and follow the key rule of DP-45 (hyphens; a dot groups
nested keys). The final names are fixed in the config key table (DP-45, DP-54) when the code is
written.

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-A36 | Every limit in the table is a config key, shown with its effective value in the start-up log and in `ulie <command> --print-config` (DP-52) | Must | Config test over the key table | M2 | [ADR-0013](../adr/0013-configuration-flags-env-yaml.md), [nfr.md](../nfr.md) NFR-SC17 |
| FR-A37 | On client disconnect or a failed socket write, the server sends `cancel` through `EngineChannel`; the engine frees the request's blocks within one step (rule and test owned by NFR-R09) | Must | Disconnect test in NFR-R09 | M2 | [architecture §5](../design-history/architecture.md) step 17, [api-and-serving](../research/domains/api-and-serving.md) R9 |

---

## 9.8 Command line

One binary, `ulie`, with subcommands. Flags are parsed with CLI11. Every long flag is also an env
var (`--max-num-seqs` = `ULIE_MAX_NUM_SEQS`) and a YAML key of the same name, with precedence
CLI > env > file > defaults ([D18](../decisions.md), [ADR-0013](../adr/0013-configuration-flags-env-yaml.md)).

| Command | What it does | Priority | First milestone |
|---|---|---|---|
| `ulie generate --model M [--prompt TEXT \| --prompts FILE] [--out FILE] [sampling flags]` | Offline generation without a server. Text to stdout, logs to stderr (NFR-LG01). Used for correctness tests against Hugging Face | Must | M1 |
| `ulie info [--json]` | Prints version, build options, compiled-in backends, CPU features, detected devices, driver and runtime versions, and whether each device is supported and why | Must | M1 (CPU), M2 (GPU) |
| `ulie bench --model M [-p N] [-n N] [-b N] [-r N] [--output json\|csv]` | Offline micro-benchmark modelled on `llama-bench`: prefill (pp) and decode (tg) tokens/s, repetitions, machine-readable output. `ulie-bench` in [nfr.md](../nfr.md) and [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) means this subcommand | Must | M1 |
| `ulie serve --model M [--host H] [--port P] [--device D] [--dtype T] [...]` | Starts the HTTP server | Must | M2 |
| `ulie serve --fake-model` | Streams tokens at a fixed rate with no model, to check the load client (NFR-P06) | Must | M2 |
| `ulie <command> --print-config` | Prints the effective config, the source of each value (default, file, env, flag), secrets shown as `***`, then exits (owned by DP-52) | Must | M1 |
| `ulie --version`, `ulie <command> --help` | Version; every flag with its default and env var name | Must | M1 |

`--model` takes a local folder, a GGUF file, or a Hub id as `repo@commit`, resolved in the
standard Hugging Face cache (NFR-S09).

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-A38 | `ulie generate` runs a prompt or a file of prompts (one JSON object per line with `prompt` or `messages` and optional sampling fields) and writes outputs as text or JSON Lines, using the same sampling code as the server | Must | CLI test on Qwen3-0.6B; greedy output equals the server's for the same prompt and seed (from M2) | M1 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [architecture §4](../design-history/architecture.md) |
| FR-A39 | **Removed:** duplicate of BC-09 and BC-10 (`ulie info` and `--json`), which own the rule | Removed | n/a | n/a | [section 6](backends-and-compatibility.md) BC-09 |
| FR-A40 | `ulie bench` reports prefill and decode tokens/s with median and min-max over `-r` repetitions, warm-up excluded, and writes JSON or CSV plus `environment.json` as the benchmark protocol requires | Must | Output schema test; the NFR-P02 result-folder check passes on its output | M1 | [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md), [benchmarking](../design-history/benchmarking.md), [nfr.md](../nfr.md) NFR-P02 |
| FR-A41 | `ulie serve` loads the model, prints the start-up summary, and only then marks `/ready` true. Key flags: `--model`, `--served-model-name`, `--host`, `--port`, `--device`, `--dtype`, `--kv-dtype`, `--max-model-len`, `--max-num-seqs`, `--max-num-batched-tokens`, `--api-key-file`, `--config`, `--allow-fallback`, `--single-process` (from M5: turns worker mode off) | Must | CLI and integration tests per flag | M2 | [ADR-0012](../adr/0012-staged-process-model.md), [ADR-0013](../adr/0013-configuration-flags-env-yaml.md), [nfr.md](../nfr.md) NFR-R14, NFR-SC10 to NFR-SC12 |
| FR-A42 | Exit codes are documented and stable: 0 success or clean drain; 1 runtime error; 2 bad usage or config (unknown key, bad value, secret as a flag); 3 unsupported platform or dtype; 4 model load failure; 5 out of memory at start | Must | One CLI test per code | M1 | [ADR-0013](../adr/0013-configuration-flags-env-yaml.md), [reliability](../research/domains/reliability.md), [nfr.md](../nfr.md) NFR-R01, NFR-R13, F-1, F-4, F-12 |
| FR-A43 | **Removed:** duplicate of DP-49 (unknown keys are errors) and DP-50 (`version:` key), which own the rule | Removed | n/a | n/a | [section 15](deployment.md) DP-49, DP-50 |
| FR-A44 | **Removed:** duplicate of DP-45 (one key table) and DP-54 (generated key page), which own the rule | Removed | n/a | n/a | [section 15](deployment.md) DP-45, DP-54 |
| FR-A45 | Python bindings and a `ulie` Python package. Scope owned by NG-13 | Won't | Scope review | n/a | [D21](../decisions.md) |

**Settled here.** [ADR-0013](../adr/0013-configuration-flags-env-yaml.md) left the name of the
"print the final config" command to the PRD. It is the `--print-config` flag on every subcommand
(`ulie <command> --print-config`), owned by DP-52.

---

## 9.9 Not in v1

| Item | Status | Why | Source |
|---|---|---|---|
| Public gRPC API | Won't (v1); internal only if worker mode needs it | No client asks for it; second API to secure | [D16](../decisions.md), [api-and-serving](../research/domains/api-and-serving.md) F3 |
| WebSocket | Won't | Only helps stateful Responses loops | [ADR-0011](../adr/0011-openai-compatible-http-api.md) |
| Own client SDK | Won't | `openai` SDK already works | [D16](../decisions.md) |
| Structured outputs, tool calling, Responses API | Later (FR-A27, FR-A28, FR-A13) | Order: grammar → tools → Responses | [recommended-stack §1](../research/recommended-stack.md) |
| Multimodal inputs | Later; parts get 400 (FR-A15) | No media decoders in v1, so no SSRF surface | [nfr.md §2](../nfr.md) threat model |
| Per-key quotas | Could, after v1.0 (NFR-S18) | Admission control comes first | [api-and-serving](../research/domains/api-and-serving.md) F8 |
| Multi-model serving, LoRA adapters per request | Won't (v1) | One model per process; replicas scale out | [nfr.md](../nfr.md) NFR-SC23 |

---

## 9.10 How the API is tested

| Test | What it covers | Runs where | First milestone |
|---|---|---|---|
| `openai` SDK suite (pinned) | FR-A02, FR-A06 to FR-A09, FR-A20, FR-A30 | CPU CI, tiny model | M2 |
| Golden-file JSON and SSE | FR-A20, FR-A25 | CPU CI | M2 |
| Field validation, one test per field | FR-A15 to FR-A19 | CPU CI | M2 |
| Request-JSON fuzz target | FR-A16 (with NFR-S04) | CI (ClusterFuzzLite) | M2 |
| Route-table auth test | FR-A12 (with NFR-S13) | CPU CI | M2 |
| Disconnect, deadline and overload tests | FR-A37 (with NFR-R08 to NFR-R10) | CPU CI; T4 at milestones | M2 / M3 |
| Load gates at 1 / 10 / 50 / 100 streams | Connection model (NFR-SC20) | CPU, T4 | M3 |
| lm-eval through the server | FR-A22, FR-A23 | CPU (small task); GPU at milestones | M4 |

## 9.11 Open points for owner review

| # | Point | Proposal |
|---|---|---|
| 1 | `n>1` was "400 in v1" in the research, but NFR-S19 sets an `n` cap of 8 | Decided 2026-11-26 (owner): `n=1` at M2 (Must); `n>1` as Must at M3 (FR-A26); beam search as Should at M4 (FR-S20). The cap stays 8 |
| 2 | Should `/tokenize` and `/detokenize` exist? | Could, M3. They are cheap and help clients count tokens |
| 3 | Exit-code numbers (FR-A42) | As listed; change before M1 closes if they clash with a tool convention |
| 4 | Responses API for the agent story | Stays Later, after tool calling, as the research suggests |
| 5 | Timeout ending for a stream that already sent tokens: `finish_reason: "length"` or an SSE `error` event (NFR-R22) | Decide at M3, when deadlines are built |

## 9.12 Links

- [api-and-serving](../research/domains/api-and-serving.md): F1 contract, F3 transports, F6-F8 grammar, tools, auth; "Other recommendations"; "Impact on the PRD"
- [recommended-stack](../research/recommended-stack.md): §1 client and API, §2 serving, §12 config
- [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md): logprobs and lm-eval needs
- [model-architectures](../research/domains/model-architectures.md): reasoning output
- [ADR-0011](../adr/0011-openai-compatible-http-api.md), [ADR-0012](../adr/0012-staged-process-model.md), [ADR-0013](../adr/0013-configuration-flags-env-yaml.md), [ADR-0020](../adr/0020-security-model.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md)
- [nfr.md](../nfr.md): §2 security, §3 logging, §4 health and metrics, §5 errors, §6 limits
