# src/server/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

The HTTP front end: OpenAI-compatible API with Server-Sent Events.

| Item | Plan |
|---|---|
| Goes here | `/v1/chat/completions`, `/v1/completions` (plain and SSE), `/v1/models`, `/health`, `/ready`, `/metrics` endpoint, OpenAI-style errors, disconnect cancels the request |
| Never here | Scheduling or model logic; blocking calls on the engine thread |
| Key interfaces | `HttpServer`, request and response JSON types |
| Depends on | engine, obs, tokenizer; cpp-httplib, nlohmann/json |
| Planned build day | Day 8, 2026-12-07 (T17); /metrics Day 9 (T18) |

Design: [server-api](../../docs/design/modules/server-api.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
