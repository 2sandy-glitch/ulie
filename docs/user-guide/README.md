# User guide

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

For people who run ULIE: on a laptop, a workstation or a server. It assumes ULIE is installed
([installation](../getting-started/installation.md)). Building and changing ULIE is in the
[developer guide](../developer-guide/README.md).

> **Status:** every page here is a skeleton for v0.1.0. Sections marked **planned** describe the
> intended behaviour. They become real instructions when the code lands and is tested.

| Page | What it covers |
|---|---|
| [running.md](running.md) | The `ulie` commands: `serve`, `generate`, `doctor`, `selftest`, `bench`; start-up, shutdown, exit codes |
| [configuration.md](configuration.md) | Settings: flags and `ULIE_*` environment variables; the main keys and defaults |
| [api.md](api.md) | OpenAI-compatible HTTP endpoints and streaming (SSE) |
| [models.md](models.md) | Supported and planned model families and formats |
| [hardware.md](hardware.md) | GPU and CPU targets, run-time detection, fallbacks |

## Release scope

What v0.1.0 includes and what moves later is fixed in [plan/scope.md](../plan/scope.md).
This guide only documents what is in that scope. Later items are listed once, as "after v0.1.0".
