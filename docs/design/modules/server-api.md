# Module: server and API

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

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

Logprobs and `n` > 1 (stretch), tools, structured outputs, reasoning split, Anthropic Messages,
Responses API, TLS (put a reverse proxy in front).

## Decisions

D16, [ADR-0011](../../adr/0011-openai-compatible-http-api.md),
[ADR-0020](../../adr/0020-security-model.md).
