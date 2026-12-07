# ADR-0003: Language: C++20 core and C++ HTTP server in one binary

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Decision record | D9 in [../decisions.md](../decisions.md) (settles R1) |
| Supersedes / Amends | Amends D6 (drops its TensorRT-LLM argument; keeps C++) |

## Context
- D6 chose "the whole engine in C++, one binary, no Python at run time".
- The owner's brief asks for a C++/CUDA core with a Python API server (R1 in
  [../research/README.md](../research/README.md)).
- D6 cited TensorRT-LLM as a C++-core engine. That is no longer true: release 1.3.0 removed
  the C++ Executor API and `cpp_only` build; its loop and server are now Python
  ([tensorrt-llm](../research/engines/tensorrt-llm.md)).
- A Python front end is a measured bottleneck only at very high load (vLLM RFC: tiny model,
  4x GB200, 1024 streams). At our scale (one T4, tens of streams) the effect is small, so speed
  is not the deciding factor ([api-and-serving](../research/domains/api-and-serving.md) F5).
- SGLang's multi-process layout exists mainly to escape the Python GIL; a C++ engine does not
  have that problem ([sglang](../research/engines/sglang.md)).

## Decision drivers
- One artefact: unzip and run, no admin, works offline and on Windows.
- Small images (vLLM-class Python images are 7-15 GB).
- Effort for one developer.
- Learning value and engineering depth.
- Keep the choice reversible.

## Options considered
From [deployment-and-environments](../research/domains/deployment-and-environments.md) (R1).

| Option | Pros | Cons |
|---|---|---|
| A. All C++, one binary (D6) | Small; easy deploy; native Windows | Server plumbing by hand |
| B. C++ core + Python server (brief) | Less server work; common skill | Python + deps to ship; large images; two runtimes |
| C. C++ core with C API + C++ server in the same binary; optional Python bindings later | Small product; easy deploy; native Windows; front end swappable later | Highest early effort of the three; bindings tool not chosen |

## Decision
- **Option C.** C++20 core library (scheduler, KV manager, model runner, ops registry) with a
  small, versioned C API (token in, token stream out: submit, stream, cancel, stats).
- The OpenAI-compatible HTTP server is C++ (cpp-httplib behind an `HttpServer` interface) and
  lives in the same `ulie` binary.
- Python only in `tools/` and tests: reference logits from HF transformers, charts, benchmark
  drivers. Never needed at run time. Python bindings are not in v1 (D21).
- If a Python or Rust front end is ever added, it runs as a separate process over the engine
  API, not inside the engine.

## Consequences
- **Good:** one binary per backend; small Docker images; native Windows CPU build; no GIL.
- **Good:** the narrow engine API keeps R1 and R9 reversible.
- **Bad:** more hand-written plumbing (HTTP, SSE, request schema) than with FastAPI.
- **Bad:** iterating is slower than in notebooks; GPU work happens over SSH.
- **Risk:** cpp-httplib is blocking, one thread per connection. Mitigation: stream limits and
  load tests at 1/10/50/100 streams; swap to an async server only if tests demand it.
- **Confidence:** medium (as the research says).

## How we check it
- Release check: the shipped tar/zip and Docker image contain no Python interpreter, and
  `ulie serve` runs on a clean machine with only the GPU driver installed.
- CI grep: no Python imports or embedding headers under `src/`.
- Load test at 1/10/50/100 streams before each serving milestone; results in the write-up.
- A smoke test with the official `openai` SDK (pinned) passes against `ulie`.

## Links
- [../research/README.md](../research/README.md) (R1)
- [../research/domains/api-and-serving.md](../research/domains/api-and-serving.md)
- [../research/domains/deployment-and-environments.md](../research/domains/deployment-and-environments.md)
- [../research/engines/tensorrt-llm.md](../research/engines/tensorrt-llm.md)
- [../research/engines/sglang.md](../research/engines/sglang.md)
- [../research/engines/llama-cpp.md](../research/engines/llama-cpp.md)
- [../research/recommended-stack.md](../research/recommended-stack.md) (sections 1, 2, 12)
