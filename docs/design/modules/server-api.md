# Module: server and API

**Owner:** Santhosh · **Status:** in progress (T17 built on the T11 CPU path) · **Last updated:** 2026-12-02 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/server/`. Part of [architecture v2](../README.md), section 6. User-facing endpoint
docs: [user-guide/api.md](../../user-guide/api.md).

## Purpose

Give clients an OpenAI-compatible HTTP API, guard the engine from bad or excess input, and stream
tokens back as text.

## Endpoints in v0.1.0

| Endpoint | Notes |
|---|---|
| `POST /v1/chat/completions` | messages, `stream`, `max_tokens` / `max_completion_tokens`, temperature, top_p, top_k, seed, stop |
| `POST /v1/completions` | prompt string or token ids |
| `GET /v1/models` | the loaded model, its dtype and device |
| `GET /health` | process is alive |
| `GET /ready` | model loaded and not draining |
| `GET /metrics` | Prometheus text (see [observability](observability.md)) |

## Responsibilities

| Area | What it does |
|---|---|
| HTTP + SSE | cpp-httplib, one thread per connection; SSE `data:` chunks, usage chunk, `data: [DONE]`; keep-alive comments |
| Auth | Bearer keys from env or file; constant-time compare; `/health` and `/ready` open |
| Limits | body size, prompt and output tokens, stop strings, wall time; bad input = 4xx with an OpenAI-style error body |
| Template + tokenize | through the [tokenizer](tokenizer.md) module |
| Admission | Submit to `EngineChannel`; queue full = 503 + `Retry-After` |
| Detokenize | Streaming decode, stop-string hold-back |
| Cancel | On disconnect or write failure, cancel the request |
| Drain | On SIGTERM: `/ready` goes false, stop accepting, finish in-flight work up to a timeout |

## Interface sketch

```cpp
class Server {
 public:
  static Result<std::unique_ptr<Server>> create(const ServerConfig&, EngineChannel&,
                                                const Tokenizer&, const ChatTemplate&);
  Status listen(std::string_view host, int port);   // blocks until drained
  void drain(std::chrono::seconds timeout);
};

Result<ChatRequest> parse_chat_request(const Json&, const Limits&);  // fuzzed
void write_sse_chunk(SseWriter&, const ChatChunk&);
```

## Depends on

[core](core.md), [tokenizer](tokenizer.md), [engine-loop](engine-loop.md) (channel only),
[observability](observability.md). Third party: cpp-httplib, nlohmann::json.

## Build days

| Day | Date | Work |
|---|---|---|
| 8 | 2026-12-07 | Request structs, parser, limits, error bodies |
| 9 | 2026-12-08 | HTTP + SSE, chat endpoint end to end on CPU |
| 10 | 2026-12-09 | `/v1/completions`, `/v1/models`, health, ready, drain |

## Tests

- The official `openai` Python client (tests only) streams a chat end to end.
- One negative test per limit; each returns 4xx, never a crash.
- Fuzz targets for request JSON and the SSE writer.
- Disconnect mid-stream frees the request's blocks.

## Not in v0.1.0

Tools, structured outputs, reasoning split, Anthropic Messages,
Responses API, TLS (put a reverse proxy in front).

## As built (T17, 2026-12-02)

Library `ulie::server` (`src/server/`), used by `ulie serve` (`apps/ulie/serve_command.cpp`).
One job per file:

| File | What it does |
|---|---|
| `runners/engine_channel.h/.cpp` | The narrow engine interface (FR-A04): `submit(EngineRequest) -> RequestStream`, `cancel(id)`, `state()`, `stats()`, `begin_drain()`, `shutdown(timeout)`. `EngineEvent` = new token ids, `finish` (`stop`, `length`, `abort`, `error`), error status, completion count |
| `runners/serial_engine.h/.cpp` | `SerialEngine`: one engine thread, a bounded wait queue (`max-queue`; full = `kResourceExhausted`), cancel of a queued or the running request, drain and shutdown with a timeout. Runs a `SequenceRunner` |
| `runners/batch_engine.h/.cpp` | `BatchEngine` (T15): the `EngineChannel` over `engine::Engine`, the engine loop with continuous batching; one `RequestStream` per live request, filled by the engine thread. What `ulie serve` runs for a real model |
| `runners/cpu_greedy_runner.h/.cpp` | `SequenceRunner` over `engine::greedy_generate` (T11). Greedy only; no longer used by `ulie serve` since T15 (kept for single-sequence tests) |
| `runners/fake_runner.h/.cpp` | Deterministic fake runner (tests and `--fake-engine` only): bytes of a fixed reply, delay, EOS-after, fail-after, pause/resume |
| `text/text_codec.h`, `hf_text_codec.*`, `byte_codec.*` | What the API needs from a tokenizer: `render_chat` (template, `enable_thinking`), `encode`, `min_tokens` (a lower bound that is cheap), a streaming decoder, `vocab_size`. HF = the model's tokenizer and `ChatTemplate`; byte = one id per byte for the fake engine |
| `openai/request_types.h`, `openai/request_parser.cpp` | Strict parsing of chat and completion JSON into structs; every field type- and range-checked; deny-list; unknown fields collected by name; token limits and context check; JSON depth pre-check (64) |
| `http/api_error.h/.cpp` | `ApiError` and the OpenAI envelope; the status table |
| `openai/openai_json.h/.cpp` | Response objects, stream chunks, usage chunk, SSE framing (`data:`, `[DONE]`, `: keep-alive`); JSON dumped with invalid UTF-8 replaced |
| `text/stop_matcher.h/.cpp` | Stop strings across token boundaries with hold-back of possible prefixes |
| `http/auth.h/.cpp` | `constant_time_equal`; `ApiKeys` from `ULIE_API_KEY` and the key file; Bearer check against every key without early exit |
| `http/http_server.h`, `http/httplib_server.cpp` | ULIE's `HttpServer` interface; the cpp-httplib implementation is the only file that includes `httplib.h`. Every method and path goes to one handler; library-made errors (413, bad framing) get the JSON envelope |
| `api_server.h/.cpp` | Route table with an auth class per route (FR-A12), auth, 404/405, `/health`, `/ready`, `/v1/models`, `/v1/models/{id}`, minimal `/metrics`, request ids |
| `generation.cpp` | Chat and completions: parse, render/tokenize, limits, admission (503 + `Retry-After`), then a plain JSON answer or an SSE stream; disconnect cancels; mid-stream failure = error event |

Behaviour notes:

| Topic | As built |
|---|---|
| Detokenize | In the server (per request `TokenDecoder` + `StopMatcher`); engine events carry token ids only, so T15 does not need the tokenizer |
| Long text | Before tokenizing: when `min_tokens` of the prompt or of the rendered chat is over `max-prompt-tokens`, 400 at once with "at least N tokens". A text whose bound is lower is tokenized and counted |
| Disconnect | Stream: a failed write or `is_writable() == false` at each 250 ms poll cancels. Plain: `is_connection_closed()` at each poll |
| End of a request | Recorded once: cancel, finish line, metrics. A streamed response owns its `Generation`; the HTTP server never calls its body when the client left before the headers or the server stops, so `~Generation` records `abort` when nothing else did. A response must not outlive `ApiServer` and the engine: destroy the `HttpServer` first |
| Keep-alive | `: keep-alive` after 15 s without a write |
| Media type | Both POST routes answer 415 unless the `Content-Type` is `application/json` (parameters ignored, any case); after the key check, before the body is parsed. A missing header is refused too: `fetch()` with an untyped `Blob` sends none, and like `text/plain` it needs no CORS preflight. The preflight (OPTIONS) gets an error without CORS headers, so browsers stop there. vLLM refuses the same requests with 400 |
| Request id | `X-Request-Id` on every response; equals the response `id`; a valid client id is reused |
| `Retry-After` | `max(1, waiting requests)` seconds |
| Drain | SIGINT/SIGTERM: `/ready` 503, new requests 503 `draining`, admitted requests run up to `drain-timeout-s`, the rest are cancelled, the HTTP server stops, exit 0 |
| Not yet | Sampling (T16), batching (T15), request deadline (504), connection limits, per-request finish log fields of T18, `/metrics` beyond two gauges (T18), fuzz target for request JSON |

Tests: `tests/unit/server/` (parser per field and limit, envelope, SSE framing, stop strings,
UTF-8 hold-back, constant-time compare, key loading, serial engine, and the whole API through real
HTTP on an ephemeral port with the fake engine: auth route table, 404/405/413, queue full 503,
keep-alive, mid-stream error, disconnect cancel, also before the headers, drain; a streamed response
that is dropped without running, `dropped_response_test.cpp`); smoke tests for `ulie serve` usage errors;
`sdk.openai_fake` and `sdk.openai_tiny_qwen3` (ctest label `sdk`) run the pinned `openai` SDK
(`tools/sdk-test/`) against `ulie serve`.

## As built (ST4): log-probabilities

| Part | What it does |
|---|---|
| `openai/request_parser.cpp` | chat `logprobs` + `top_logprobs`, completions `logprobs: N`; both become `SamplingParams::logprobs`. 0-20; 400 when the `logprobs` setting is off |
| `text/logprob_track.h/.cpp` | Keeps an entry until text that starts at or before its token's first character is released, so entries follow the text through split characters and stop-string hold-back. The end token and a stop string's tokens are never released |
| `TextCodec::token_bytes` | The real bytes of one id (`Tokenizer::token_bytes`), also for part of a character |
| `openai/openai_json.cpp` | `logprobs_json`: the chat and the completions shape |

User-facing rules: [api.md](../../user-guide/api.md#41-log-probabilities-st4).

## As built (ST3): several choices

A `Generation` holds one `Choice` per answer (decoder, stop matcher, log-probability track, counters).
`drive()` reads the one event stream until every choice has ended; `handle_event()` decodes one event.
A stop string ends its choice only (`cancel_choice`); an engine error or a lost client ends the whole
request. The metrics and the finish line count one request, with the output tokens of all choices;
the finish reason is `stop` when every choice stopped, else `length`. The serial engine (fake engine,
tests) runs choices one after the other.

## As built (T40): overload

| Part | What it does |
|---|---|
| 503 | `server_is_overloaded`; the message names the full limit (wait queue or KV cache budget). `Retry-After` is still `max(1, waiting)` seconds |
| `http_threads()` | One HTTP thread per running and per waiting answer, plus 16. The library's default (CPU threads - 1, at least 8) made clients over that number wait unseen for a thread instead of getting a 503 |
| Context limit | `ulie serve` lowers `max-model-len` to what the KV pool holds, with a warning |
| Overload test | `tests/unit/server/http_load_test.cpp` |

Body size stays limited per request (`max-body-bytes`), and the threads bound how many bodies are read
at once.

## Decisions

D16, [ADR-0011](../../adr/0011-openai-compatible-http-api.md),
[ADR-0020](../../adr/0020-security-model.md).
