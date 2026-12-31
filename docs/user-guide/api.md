# HTTP API

**Owner:** Santhosh · **Status:** in progress (built in T17, CPU) · **Last updated:** 2026-12-02 · **Applies to:** v0.1.0 (December 2026)

ULIE follows the OpenAI HTTP API so existing clients work unchanged
([ADR-0011](../adr/0011-openai-compatible-http-api.md)). Field-by-field requirements:
[prd/api.md](../prd/api.md). Start the server with `ulie serve` ([running](running.md)).

> **State (T15).** The server runs the engine loop on the CPU in FP32: continuous batching (up to
> `max-num-seqs` requests per step, `max-num-batched-tokens` tokens per step, long prompts in
> chunks), a paged KV cache sized by `kv-cache-mib`, and the T16 sampler (`temperature`, `top_p`,
> `top_k`, `seed` are applied). Requests over `max-queue` get 503.

## 1. Endpoints

| Method and path | Purpose | Auth |
|---|---|---|
| `POST /v1/chat/completions` | Chat; the model's chat template is applied by ULIE | key |
| `POST /v1/completions` | Plain prompt completion (`prompt` string or token ids) | key |
| `GET /v1/models` | The served model, with a `ulie` object (source, architecture, backend, dtype, engine, max_model_len) | key |
| `GET /v1/models/{id}` | One model; another id gets 404 `model_not_found` | key |
| `GET /health` | Liveness: 200 `{"status":"ok"}` | open |
| `GET /ready` | Readiness: 200 `{"status":"ready"}`, else 503 `{"status":"draining"}` (or `loading`, `stopped`) | open |
| `GET /metrics` | Prometheus text with vLLM-style names (`ulie_` prefix): queue, running, KV use, token counters, and histograms for queue time, prefill time, TTFT, inter-token latency, decode time and end-to-end latency. List: [observability](../design/modules/observability.md#as-built-t18-2026-12-07) | key |

Any other path gets 404, and a wrong method on a known path gets 405, both as JSON errors.

Both `POST` endpoints need the header `Content-Type: application/json`; parameters such as
`; charset=utf-8` are fine. Another type, or no header, gets 415: a web page can send such requests
to a server on your machine without the browser asking first, so ULIE does not read them. The OpenAI
SDKs send the header; with `curl -d` add it yourself.

## 2. Authentication

- Keys come from `ULIE_API_KEY` and/or `--api-key-file FILE` (one key per line). Never a flag:
  `--api-key` is refused at start-up (exit 2).
- When a key is set, **every route except `/health` and `/ready` needs it**, unknown paths and
  `/metrics` included: `Authorization: Bearer <key>`. Keys are compared in constant time.
- With no key, all routes are open and the start-up log says so at `warn`. The server binds
  `127.0.0.1` by default; another host needs `--host`.
- The `Authorization` header and key values are never logged or echoed in errors.

## 3. Request fields

| Field | `chat` | `completions` | As built (T17) |
|---|---|---|---|
| `model` | yes | yes | Must equal the served name, or be omitted; another name gets 404 `model_not_found` |
| `messages` | yes | - | Roles `system`, `developer` (as `system`), `user`, `assistant`. `content` is a string or an array of `text` parts (joined). Image, audio and file parts get 400 `unsupported_content`; `tool` messages and `tool_calls` get 400 |
| `prompt` | - | yes | String, array of token ids (each `< vocab_size`), or a one-item array of either. Several prompts get 400 (v0.2) |
| `max_tokens` / `max_completion_tokens` | yes | yes | 1 to `max-output-tokens`; on chat `max_completion_tokens` wins. Default: chat = what is left of the context; completions = 16 (OpenAI's default) |
| `temperature`, `top_p` | yes | yes | Ranges 0-2 and (0, 1]. Not applied yet (greedy) |
| `top_k` (extension) | yes | yes | -1 or 0 = off, up to the vocabulary size. Not applied yet |
| `seed` | yes | yes | Any integer. Not applied yet |
| `stop` | yes | yes | String or array; at most `max-stop-strings` (8), each 1 to `max-stop-len` (256) bytes. Matched across token boundaries; the stop text is not returned |
| `stream` | yes | yes | Server-sent events, section 4 |
| `stream_options.include_usage` | yes | yes | A final usage chunk. `stream_options` without `stream: true` gets 400 |
| `n` | yes | yes | 1 to `max-n`: several answers from one prompt, section 4.2 |
| `logprobs`, `top_logprobs` | bool, 0-20 | - | Log-probabilities of the output tokens, section 4.1. `top_logprobs` needs `logprobs: true` |
| `logprobs` (count) | - | 0-20 | The same in the completions format; `0` gives the sampled token's value only |
| `chat_template_kwargs` (extension) | yes | - | Only `enable_thinking` (bool), for Qwen3; other keys get 400 |
| `presence_penalty`, `frequency_penalty`, `min_p`, `repetition_penalty`, `logit_bias`, `use_beam_search` | yes | yes | Range-checked; only the neutral value is accepted until the sampler supports them |
| `response_format` | `{"type":"text"}` | - | Other formats get 400 |
| `tools`, `tool_choice`, `functions`, `function_call` | empty / `"none"` | - | Otherwise 400 |
| `echo`, `best_of`, `suffix` | - | `false`, equal to `n`, absent | Otherwise 400 |
| `chat_template`, `code_revision`, `revision`, `trust_remote_code` | always 400 | always 400 | Deny-list: templates and code come only from the server's model (FR-A18) |
| `user`, `metadata`, `safety_identifier`, `reasoning_effort`, `store`, any other unknown field | ignored | ignored | Logged by name only, at `debug` (FR-A19), so newer clients keep working |

ULIE extensions: `top_k` and `chat_template_kwargs` (same names vLLM uses), and the `ulie` object
in `/v1/models`.

## 4. Responses and streaming

Non-streamed: the standard `chat.completion` or `text_completion` object with `id`, `object`,
`created`, `model`, `system_fingerprint`, `choices` (`finish_reason` is `stop` for an
end-of-sequence id or a stop string, `length` for `max_tokens`) and `usage` (with
`prompt_tokens_details.cached_tokens`: the prompt tokens served from the prefix cache, in whole
blocks of 16; 0 with `prefix-caching = off`). The `id` equals the `X-Request-Id` response header; a
client `X-Request-Id` of 1-64 characters from `[A-Za-z0-9._-]` is reused, otherwise a new id is
made.

Streamed (`Content-Type: text/event-stream`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`):

```text
data: {"id":"...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null,...}]}

data: {...,"choices":[{"index":0,"delta":{"content":"Paris"},"finish_reason":null,...}]}

data: {...,"choices":[{"index":0,"delta":{},"finish_reason":"stop",...}]}

data: {...,"choices":[],"usage":{"prompt_tokens":24,"completion_tokens":2,"total_tokens":26,...}}

data: [DONE]

```

- One `data:` event per decoded text piece. Pieces are whole UTF-8 characters; text that may be the
  start of a stop string is held back until it is decided.
- The chat stream starts with the `role` chunk; completions chunks carry `text`.
- The usage chunk (empty `choices`) is sent only with `stream_options.include_usage`; then the
  other chunks carry `"usage": null`, as OpenAI does.
- While no token arrives, a `: keep-alive` comment is sent every 15 s.
- A failure after the stream has started (status 200 already sent) ends it with one
  `data: {"error": {...}}` event and no `[DONE]`.
- If the client disconnects (or a write fails), the request is cancelled in the engine, also when it
  leaves before the first byte of the answer. A non-streamed request is cancelled too when its client
  goes away.

### 4.1 Log-probabilities (ST4)

Ask with `logprobs: true` and `top_logprobs: N` on chat, or `logprobs: N` on completions. Each
choice (plain) or each text chunk (streamed) then carries a `logprobs` object:

| Endpoint | Shape |
|---|---|
| chat | `{"content": [{"token", "logprob", "bytes", "top_logprobs": [{"token", "logprob", "bytes"}, ...]}, ...], "refusal": null}` |
| completions | `{"tokens": [...], "token_logprobs": [...], "top_logprobs": [{token: logprob, ...}, ...], "text_offset": [...]}` |

- **Which distribution:** the natural-log softmax of the model's raw logits, **before**
  `temperature`, `top_p`, `top_k`, penalties and logit bias (FR-D10). A sampled token can therefore
  be outside the top list, and the values are the same at any temperature. The OpenAI reference
  does not state this point.
- **Which tokens:** the tokens of the returned text. The end-of-sequence token and the tokens of a
  matched stop string are left out, so `usage.completion_tokens` can be larger than the list.
- **Order:** highest first, ties to the lower token id. In completions the map also holds the
  sampled token, so it can have N + 1 entries; two tokens with the same text share one entry (the
  higher value).
- **Partial characters:** a token that holds only part of a character shows U+FFFD in chat, where
  `bytes` is exact, and `bytes:\xe0` in completions. An id that the tokenizer does not know (some
  models pad their vocabulary) is `token_id:N` with `bytes: null`.
  Such an id adds no text to the answer and counts in `usage.completion_tokens`.
- `text_offset` counts characters from the start of the returned text.
- **Streaming:** an entry is sent with the chunk that holds the first character of its token.
- **GPU:** the values come from the logits the GPU computed. With the default 16-bit weights they
  differ more from an FP32 run than with `--gpu-weight-dtype f32`.
- `--logprobs off` refuses these requests with 400.

### 4.2 Several answers (`n` > 1, ST3)

- The prompt is computed once and its KV cache is shared; each answer then runs on its own and takes
  one of the `max-num-seqs` slots.
- **Seeds:** answer `i` uses `seed + i`. It is the same text as a single request with that seed (on
  the CPU always; on the GPU batch sizes can change logits in the last bits). With `temperature: 0`
  all answers are equal.
- Plain: `choices` in index order. Streamed: chunks of different answers are mixed; use `index`. Each
  answer has its own role chunk (chat) and its own finish chunk.
- `usage` counts the prompt once and the output tokens of all answers.
- `max_tokens`, `stop` and `logprobs` apply to each answer.

## 5. Errors

Every error is JSON: `{"error": {"message", "type", "param", "code"}}`. `param` names the field
(or is `null`); messages name the limit and never echo prompt text or keys.

| HTTP | `type` | `code` | When | `openai` SDK class |
|---|---|---|---|---|
| 400 | `invalid_request_error` | `invalid_parameter`, `invalid_json`, `unsupported_parameter`, `unsupported_content`, `context_length_exceeded` | Bad JSON (or nested deeper than 64), wrong type or range, a feature not built yet, a limit, prompt + `max_tokens` over the context | `BadRequestError` |
| 401 | `authentication_error` | `invalid_api_key` | Missing or wrong key | `AuthenticationError` |
| 404 | `not_found_error` | `model_not_found`, `not_found` | Wrong `model`, unknown path | `NotFoundError` |
| 405 | `invalid_request_error` | `method_not_allowed` | Wrong method on a known path | `APIStatusError` |
| 413 | `invalid_request_error` | `request_too_large` | Body over `max-body-bytes` (8 MiB) | `APIStatusError` |
| 415 | `invalid_request_error` | `unsupported_content_type` | `Content-Type` is missing or not `application/json` | `APIStatusError` |
| 429 | `rate_limit_error` | - | Reserved for per-key limits (after v1.0); never used for overload | - |
| 500 | `server_error` | `internal_error` | The engine failed; the message has the request id, never internals | `InternalServerError` |
| 503 | `server_error` | `server_is_overloaded`, `draining` | Wait queue full (`max-queue`), KV cache budget full (`admission-kv-percent`), or shutting down. The message says which. Always with `Retry-After` (seconds, at least 1, grows with the queue) | `APIStatusError` |

**Retries:** the `openai` SDK retries 429 and 5xx twice by default, so one prompt may be generated
more than once. The server never retries. Pass `max_retries=0` if that matters.

## 6. Limits

| Limit | Key | Default | Over the limit |
|---|---|---|---|
| Body size | `max-body-bytes` | 8 MiB | 413 |
| Context (prompt + output) | `max-model-len` | the model's `max_position_embeddings`, or what the KV cache holds if that is less | 400 `context_length_exceeded` |
| Prompt tokens | `max-prompt-tokens` | `max-model-len` | 400 `context_length_exceeded`; the message has the limit and the number of tokens. A text that is far too long is refused before it is tokenized, then the message says "at least N tokens" |
| `max_tokens` | `max-output-tokens` | `max-model-len` | 400 |
| Stop strings, count and bytes | `max-stop-strings`, `max-stop-len` | 8, 256 | 400 |
| Chat messages | `max-messages` | 1024 | 400 |
| Token ids in `prompt` | vocabulary size | - | 400 |
| `n` | `max-n`, and never more than `max-num-seqs` | 8 | 400 |
| `top_logprobs`, completions `logprobs` | - | 20 | 400 |
| Waiting answers (a request counts `n` times) | `max-queue` | `max-num-seqs` | 503 + `Retry-After` |
| KV cache asked for by accepted requests | `admission-kv-percent` | 400% of the pool | 503 + `Retry-After` |

## 7. Examples

```sh
export ULIE_API_KEY=change-me
ulie serve --model ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/<sha> &

curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $ULIE_API_KEY" -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
       "max_tokens": 12, "chat_template_kwargs": {"enable_thinking": false}}'
# {"choices":[{"finish_reason":"stop","index":0,"logprobs":null,"message":{"content":"Paris","role":"assistant"}}],
#  ..."model":"Qwen/Qwen3-0.6B","object":"chat.completion",...,"usage":{"completion_tokens":2,"prompt_tokens":24,...}}

curl -N http://127.0.0.1:8000/v1/completions -H "Authorization: Bearer $ULIE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of France is", "max_tokens": 6, "stream": true}'
# data: {...,"choices":[{"finish_reason":null,"index":0,"logprobs":null,"text":" Paris"}],...}
# ...
# data: [DONE]
```

With the official Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="change-me", max_retries=0)
model = client.models.list().data[0].id
r = client.chat.completions.create(model=model, max_tokens=32,
                                   messages=[{"role": "user", "content": "Hello!"}])
print(r.choices[0].message.content)
for chunk in client.chat.completions.create(model=model, max_tokens=32, stream=True,
                                            stream_options={"include_usage": True},
                                            messages=[{"role": "user", "content": "Hello!"}]):
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
```

The SDK compatibility test is `tools/sdk-test/run_sdk_test.py` (`ctest -L sdk`).

## After v0.1.0

Structured outputs and tools, reasoning split, Anthropic Messages API,
Responses API, embeddings. TLS stays at a reverse proxy.
