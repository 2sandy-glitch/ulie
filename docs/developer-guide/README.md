# Developer guide

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

For people who build, test or change ULIE, including AI coding agents. Start with
[CONTRIBUTING.md](../../CONTRIBUTING.md) for the contribution rules and
[AGENTS.md](../../AGENTS.md) for agent rules. The design itself is in [docs/design](../design/README.md).

## Reading order

| # | Page | Read it when |
|---|---|---|
| 0 | [workflow.md](workflow.md) | Before any change: branches, commits, CI, who does what |
| 1 | [repository-layout.md](repository-layout.md) | Before touching anything: where code goes |
| 2 | [building.md](building.md) | Setting up a machine |
| 3 | [coding-standards.md](coding-standards.md) | Before the first change |
| 4 | [testing.md](testing.md) | Before the first change: tests come first |
| 5 | [test-kit.md](test-kit.md) | Working on `ulie doctor` / `selftest` / `bench` or validating a machine |
| 6 | [adding-a-model.md](adding-a-model.md) | Adding a model architecture |
| 7 | [adding-a-kernel.md](adding-a-kernel.md) | Adding or replacing a GPU/CPU kernel |
| 8 | [adding-a-backend.md](adding-a-backend.md) | Adding a device backend |
| 9 | [benchmarking.md](benchmarking.md) | Before publishing any number |
| 10 | [debugging-and-profiling.md](debugging-and-profiling.md) | Something is wrong or slow |
| 11 | [releasing.md](releasing.md) | Preparing a release |

## Rules that apply everywhere

| Rule | Source |
|---|---|
| Tests land before the code they test; locked goldens change only with Santhosh's approval | D27, [testing](testing.md) |
| Vendor headers and calls (CUDA, HIP, cuBLAS, hipBLAS) only in `src/backends/` | D31, [coding standards](coding-standards.md) |
| Hardware features are detected at run time; a missing fast path falls back and logs | D23 |
| Changes to an interface, a new dependency or a changed decision need an RFC | D35, [rfcs](../rfcs/README.md) |
| No invented numbers; misses are reported | [benchmarking](benchmarking.md) |

## Status

No engine code exists on 2026-11-30. These pages describe the planned workflow. Each page is
checked and updated in the same change that lands the code it describes. Daily status:
[plan/status.md](../plan/status.md).
