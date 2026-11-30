# ADR-0011: OpenAI-compatible HTTP/1.1 + JSON + SSE API

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Decision record | D16 in [../decisions.md](../decisions.md) (settles R8) |
| Supersedes / Amends | None |

## Context
ULIE needs one public API. Almost every LLM client (the `openai` SDKs, LangChain, LiteLLM, IDE
plugins) calls `POST /v1/chat/completions` over HTTP and streams with Server-Sent Events (SSE).
vLLM, SGLang and llama.cpp expose nothing else publicly
([api-and-serving](../research/domains/api-and-serving.md) F3). The server is C++ in the same
binary as the engine (D9), so we need a C++ HTTP library and a JSON library.

## Decision drivers
- Works with existing clients on day one, with no SDK of our own (brief goal: extensibility, ease of use).
- One native binary, no Python at run time (D9).
- Small amount of code for one developer; the request schema and SSE writer are a learning surface.
- Must be byte-compatible with what clients parse (usage chunk, `[DONE]`).

## Options considered
| Option | Pros | Cons |
|---|---|---|
| **HTTP/1.1 + JSON + SSE only** | Every OpenAI client path uses it; works through proxies and `curl` | Text format; one open stream ties up one server thread with cpp-httplib |
| + public gRPC API | Typed, fast; used inside vLLM and SGLang | No client asks for it; second API to version and secure; vLLM's gRPC "has no authentication" |
| + WebSocket | Helps long Responses agent loops (vendor figure: up to ~40% faster) | Needs server-side state; Responses-only; niche |
| Own Python SDK | Could add ULIE-specific helpers | Pure upkeep; the official `openai` SDK already works via `base_url` |
| HTTP lib: **cpp-httplib** (MIT, header-only) | Proven in llama-server; simple; streaming via chunked content provider | Blocking, thread-per-connection; HTTP/1.1 only; Windows support is latest MSVC only |
| HTTP lib: Boost.Beast / uWebSockets (async) | Scales to many idle streams | Not researched in depth; more complex |
| JSON: **nlohmann::json** | Mature; used by llama.cpp's server | Not the fastest C++ JSON library (speed not measured here; JSON is small next to a forward pass) |

## Decision
- Public API: OpenAI-compatible **HTTP/1.1 + JSON + SSE** only.
- v1 endpoints: `/v1/chat/completions`, `/v1/completions` (with logprobs), `/v1/models`,
  `/health`, `/ready`, `/metrics` ([recommended-stack](../research/recommended-stack.md) section 1).
- HTTP server: **cpp-httplib**, behind our own `HttpServer` interface so it can be swapped.
- JSON: **nlohmann::json**. Request structs and the SSE writer are our own code.
- SDK: the official `openai` Python SDK, pinned in CI. No ULIE SDK.
- gRPC: none in v1; only as an internal protocol if processes split (see ADR-0012). No WebSocket.

## Consequences
**Good**
- Any OpenAI client works by changing `base_url`.
- No async framework or protobuf toolchain in the build.

**Bad**
- cpp-httplib holds one thread per connection. The pool (v0.67.0) is max(8, cores-1) and grows to 4x
  that, so 15-60 threads on the 8-core/16-thread laptop. That is a hard ceiling on open streams.
- TLS, quotas and multi-replica routing are left to a reverse proxy.

**Risks**
- Load tests show the thread model cannot serve 100 streams. Mitigation: swap the library behind
  `HttpServer`; the rest of the server does not change.
- OpenAI changes the schema (for example the usage chunk). Mitigation: pinned SDK tests in CI.

## How we check it
| Check | Method | First milestone |
|---|---|---|
| Official `openai` SDK test suite passes (chat, completions, streaming, usage chunk) | Automated test in CI | Phase 3 |
| SSE output byte-compatible (`data:` lines, final usage chunk with empty `choices`, `data: [DONE]`) | Golden-file test | Phase 3 |
| Load test at 1 / 10 / 50 / 100 concurrent streams; thread ceiling documented | Benchmark per [../benchmarking.md](../design-history/benchmarking.md) | Phase 3 |
| Invalid input returns 4xx, never a crash | Fuzz + negative tests | Phase 3 |

## Links
- [api-and-serving](../research/domains/api-and-serving.md): F3 transports, cpp-httplib model, options A1-A3 and B1-B2
- [recommended-stack](../research/recommended-stack.md): sections 1 and 2
- [llama-cpp](../research/engines/llama-cpp.md), [sglang](../research/engines/sglang.md)
- [security-and-supply-chain](../research/domains/security-and-supply-chain.md): input limits
