# HTTP API

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

> **Planned for v0.1.0.** ULIE follows the OpenAI HTTP API so existing clients work unchanged
> ([ADR-0011](../adr/0011-openai-compatible-http-api.md)). The detailed field-by-field
> requirements are in [prd/api.md](../prd/api.md); this page is the user view.

## 1. Endpoints

| Method and path | Purpose | v0.1.0 |
|---|---|---|
| `POST /v1/chat/completions` | Chat with messages; chat template applied by ULIE | Must |
| `POST /v1/completions` | Plain prompt completion | Must |
| `GET /v1/models` | Lists the served model | Must |
| `GET /health` | Process is alive (200) | Must |
| `GET /ready` | Model loaded and accepting requests (200), else 503 | Must |
| `GET /metrics` | Prometheus text format | Must |

## 2. Request fields (planned support)

| Field | `chat` | `completions` | v0.1.0 notes |
|---|---|---|---|
| `model` | yes | yes | Must match `served-model-name` |
| `messages` | yes | no | Roles `system`, `user`, `assistant` |
| `prompt` | no | yes | String |
| `max_tokens` / `max_completion_tokens` | yes | yes | Capped by `max-model-len` |
| `temperature`, `top_p`, `top_k` | yes | yes | `temperature: 0` means greedy |
| `seed` | yes | yes | Same seed + same input gives the same output on the same device |
| `stop` | yes | yes | Strings; matched across token boundaries |
| `stream` | yes | yes | Server-sent events |
| `stream_options.include_usage` | yes | yes | Final usage chunk |
| `n` | `1` only | `1` only | `n > 1` is stretch |
| `logprobs` | no | no | Stretch |
| `tools`, `response_format` | no | no | After v0.1.0 |

Unsupported fields return HTTP 400 with an OpenAI-style error body that names the field. They are
never silently ignored.

## 3. Streaming (SSE)

- `Content-Type: text/event-stream`. Each event is `data: {json}` and the stream ends with
  `data: [DONE]`.
- Text deltas are whole UTF-8 characters; partial bytes are held back.
- A comment line is sent periodically while a request waits, so proxies do not close the stream.
- An error after streaming has started is sent as a final event with an error object.

## 4. Errors

| HTTP | `type` (planned) | When |
|---|---|---|
| 400 | `invalid_request_error` | Bad JSON, unknown or unsupported field, prompt too long |
| 401 | `authentication_error` | API key required and missing or wrong |
| 404 | `not_found_error` | Unknown model or path |
| 503 | `server_busy` / `draining` | Queue full, or shutting down |
| 500 | `server_error` | Internal error; the request id is in the body and the logs |

## 5. Metrics (planned names)

Metric names use the `ulie_` prefix. The main ones: requests running and waiting, time to first
token, inter-token latency, end-to-end latency, prompt and generated token counts, KV blocks used,
prefix-cache hit rate, preemptions. Labels come from a fixed list. Exact names are fixed in
[design/modules/observability.md](../design/modules/observability.md).

## 6. Example clients

```sh
curl http://localhost:8000/v1/completions -H "Content-Type: application/json" \
  -d '{"model": "qwen3-0.6b", "prompt": "The capital of France is", "max_tokens": 8, "temperature": 0}'
```

Any OpenAI SDK works with `base_url="http://localhost:8000/v1"` and any API key string (or the
real key when `api-key-file` is set).

## After v0.1.0

Structured outputs and tools, Anthropic Messages API, Responses API, embeddings.
