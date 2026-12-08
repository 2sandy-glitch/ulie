# src/server/

**Owner:** Santhosh · **Status:** in progress (T17) · **Last updated:** 2026-12-02 · **Applies to:** v0.1.0 (December 2026)

The HTTP front end: OpenAI-compatible API with Server-Sent Events.

| Item | Plan |
|---|---|
| Goes here | `/v1/chat/completions`, `/v1/completions` (plain and SSE), `/v1/models`, `/health`, `/ready`, `/metrics` endpoint, OpenAI-style errors, disconnect cancels the request |
| Never here | Scheduling or model logic; blocking calls on the engine thread |
| Key interfaces | `HttpServer`, request and response JSON types |
| Depends on | engine, obs, tokenizer; cpp-httplib, nlohmann/json |
| Planned build day | Day 8, 2026-12-07 (T17); /metrics Day 9 (T18) |

T17 builds `ulie::server`: the `EngineChannel` interface (T15 adds `BatchEngine`, the engine loop with continuous batching, which `ulie serve` runs; the one-thread `SerialEngine` remains for the fake engine), request
parsing and limits, OpenAI JSON and SSE, auth, and the cpp-httplib `HttpServer`. File list:
[server-api, As built](../../docs/design/modules/server-api.md#as-built-t17-2026-12-02).

Design: [server-api](../../docs/design/modules/server-api.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
