# apps/ulie/

**Owner:** Santhosh · **Status:** in progress (T04 CLI skeleton built) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

The `ulie` command-line program: `main()` and the sub-commands. It only parses arguments and
calls the library; all engine logic lives in `src/`.

| Item | Plan |
|---|---|
| Goes here | `main.cpp`, `cli.cpp` (CLI11 app built from the config key table), `commands.cpp` (sub-command list; placeholders exit 3 until their task lands), later one file per sub-command |
| Never here | Engine, kernel or scheduler code; vendor headers |
| Depends on | The `ulie` library targets (`ulie::engine`, `ulie::server`, `ulie::testkit`) |
| Planned build day | Day 2, 2026-12-01 (T04, CLI skeleton); `generate` Day 5 (T11); `serve` Day 8 (T17); test-kit commands Day 14 (T28) |

Design: [docs/design/README.md](../../docs/design/README.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
