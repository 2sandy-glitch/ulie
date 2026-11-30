# Design history

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Superseded drafts, kept so that past reasoning, ticket IDs and section links stay readable.
Decision [D25](../decisions.md) (Phase 0 closed, doc freeze) moved them here on 2026-11-30.
They are **not updated** and are not evidence for current work. Each file starts with a line
pointing to its replacement.

| File | Was | Superseded by | Why it is kept |
|---|---|---|---|
| [architecture.md](architecture.md) | Architecture v1.0 (2026-11-24, amended 2026-11-27) | [design/README.md](../design/README.md) (architecture v2) | Full reasoning behind v2; many PRD and research links point into its sections |
| [requirements.md](requirements.md) | Pre-research requirements pointer | [PRD](../prd/README.md), [nfr.md](../nfr.md) | Old FR-/NFR- IDs may still appear in notes |
| [platform-support.md](platform-support.md) | Pre-research platform tiers pointer | [user-guide/hardware.md](../user-guide/hardware.md), [ADR-0023](../adr/0023-generality-first.md), [compatibility matrix](../testing/compatibility-matrix.md) | Shows how tiers became validation status |
| [roadmap.md](roadmap.md) | Pre-research version roadmap pointer | [plan/roadmap.md](../plan/roadmap.md), [plan/scope.md](../plan/scope.md) | History of the version plan |
| [benchmarking.md](benchmarking.md) | Benchmark method v1 | [developer-guide/benchmarking.md](../developer-guide/benchmarking.md) | Detailed method notes linked from ADRs and research |
| [mvp.md](mvp.md) | MVP definition (end of M3) | [plan/scope.md](../plan/scope.md) | Background for the v0.1.0 cut |
| [milestones.md](milestones.md) | Milestones M1-M5 and spike gates | [plan/roadmap.md](../plan/roadmap.md), [plan/timeline.md](../plan/timeline.md) | Spike gates and epic IDs are referenced by spikes and risks |
| [backlog.md](backlog.md) | Ticket backlog ULIE-xxx (about 64 weeks of work) | [plan/tasks.md](../plan/tasks.md) | tasks.md maps each task to the old tickets it replaces |

Rule: do not edit these files except to fix a broken link. New design changes go through an
[RFC](../rfcs/README.md) and are recorded in [decisions.md](../decisions.md).

v1 diagrams kept with these files: [architecture v1](../images/ulie-architecture-v1.svg) and
[request flow v1](../images/ulie-request-flow-v1.svg) (PNG copies sit next to them). The v2
diagrams are in [design/README.md](../design/README.md).
