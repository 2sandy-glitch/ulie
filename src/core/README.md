# src/core/

**Owner:** Santhosh · **Status:** in progress (T03 types, T04 logger and config built) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

Base types and plumbing every other module uses.

| Item | Plan |
|---|---|
| Goes here | dtypes, tensor view (shape, strides, no ownership), `Status`/`Result<T>`, `ULIE_CHECK`, JSON Lines logger, CLI and config (default < file < env < flag), OS wrappers (mmap, files, threads) |
| Never here | Model, device or vendor code; anything that depends on another ULIE module |
| Key interfaces | `DType`, `TensorView`, `Status`, `Logger`, `Config` |
| Depends on | Nothing inside ULIE. Third party: CLI11 (TOML config reader), nlohmann/json |
| Planned build day | Day 2, 2026-12-01 (T03, T04) |

Design: [core](../../docs/design/modules/core.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
