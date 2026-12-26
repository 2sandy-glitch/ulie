# scripts/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Helper scripts for CI and maintenance.

| Item | Plan |
|---|---|
| Goes here | Format check, vendor-include guard (D31), golden-lock check (D27), licence check (ADR-0022), doc link check |
| Never here | Build logic (that is CMake), secrets or tokens, host addresses |
| Rules | POSIX `sh`/`bash` with LF endings, plus a PowerShell twin where Windows CI needs one; each script prints what it checks and exits non-zero on failure |
| Planned build day | Day 1-2, 2026-11-30 to 2026-12-01 (T02, T05) |
| Built (T05) | `check_vendor_isolation.sh` (D31), `check_golden_lock.sh` (D27), `hooks/pre-commit` (install with `make hooks`) |
| Built (ST5) | `smoke_test.sh URL`: `/health`, `/ready`, `/v1/models` and one short chat against a running server; used by `docker/test_image.sh` |

Layout: [repository-layout.md](../docs/developer-guide/repository-layout.md)
