# include/ulie/

**Owner:** Santhosh · **Status:** in progress (T03 types built) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

Public C++ headers: the small API other programs and the `ulie` binary use.

| Item | Plan |
|---|---|
| Goes here | Engine entry points, request and output types, status codes, version macro |
| Never here | Vendor (CUDA/HIP/BLAS) headers, private module headers, implementation detail |
| Key interfaces | `ulie/version.h`, `ulie/status.h` (`Status`, `Result<T>`), `ulie/log.h`, `ulie/check.h`, `ulie/config.h`, `ulie/config_keys.h`, `ulie/env.h`, later `ulie/engine.h` |
| Depends on | C++20 standard library only |
| Planned build day | Day 2, 2026-12-01 (T03); grows with T15 and T17 |

Rules: headers use `#pragma once` and the `ulie::` namespace. The API is not stable before
v1.0 (SemVer pre-1.0). A C ABI comes later; no exceptions will cross it.

Design: [docs/design/README.md](../../docs/design/README.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
