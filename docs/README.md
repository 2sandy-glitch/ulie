# ULIE documentation

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Documentation home for ULIE (Universal LLM Inference Engine). Pages are split by audience. Read
top to bottom the first time; after that, jump to what you need.

Every current page starts with an Owner / Status / Last updated / Applies to line. Status is
**planned** (written before the code exists), **draft** or **accepted**. Pages under
[design-history/](design-history/README.md) are superseded and not updated.

## Reading order

| # | Section | For | Start here |
|---|---|---|---|
| 1 | Getting started | Everyone | [overview.md](getting-started/overview.md): how an inference engine works, in plain words |
| 2 | User guide | People who run ULIE | [user-guide/README.md](user-guide/README.md) |
| 3 | Design | Anyone changing the engine | [design/README.md](design/README.md): architecture v2 |
| 4 | Developer guide | Contributors and AI agents | [developer-guide/README.md](developer-guide/README.md) |
| 5 | Plan | Owner and contributors | [plan/README.md](plan/README.md): timeline, scope, tasks, status |
| 6 | Decisions and RFCs | Anyone proposing a change | [decisions.md](decisions.md), [rfcs/README.md](rfcs/README.md) |
| 7 | Reference | Deep detail | See the reference table below |

## 1. Getting started

- [overview.md](getting-started/overview.md): plain-language explainer, analogy, glossary.
- [installation.md](getting-started/installation.md): install per OS and backend (available from v0.1.0).
- [quickstart.md](getting-started/quickstart.md): first request in a few minutes (available from v0.1.0).

## 2. User guide

- [running.md](user-guide/running.md): commands, start-up, shutdown, exit codes.
- [configuration.md](user-guide/configuration.md): flags and `ULIE_*` environment variables.
- [api.md](user-guide/api.md): OpenAI-compatible endpoints, SSE, errors, metrics.
- [models.md](user-guide/models.md): supported and planned models.
- [hardware.md](user-guide/hardware.md): build targets, detection, fallback chain.

## 3. Design

- [design/README.md](design/README.md): architecture v2, principles, layers, engine loop, request flow.
- [design/modules/](design/README.md): one page per module (core, loader, models, tokenizer,
  ops-registry, backend-cpu, backend-cuda-hip, kernels, kv-cache, scheduler, engine-loop, sampler,
  server-api, observability, test-kit).

## 4. Developer guide

- [building.md](developer-guide/building.md), [repository-layout.md](developer-guide/repository-layout.md),
  [coding-standards.md](developer-guide/coding-standards.md).
- [testing.md](developer-guide/testing.md), [test-kit.md](developer-guide/test-kit.md),
  [benchmarking.md](developer-guide/benchmarking.md), [debugging-and-profiling.md](developer-guide/debugging-and-profiling.md).
- [adding-a-model.md](developer-guide/adding-a-model.md), [adding-a-kernel.md](developer-guide/adding-a-kernel.md),
  [adding-a-backend.md](developer-guide/adding-a-backend.md).
- [releasing.md](developer-guide/releasing.md): versioning, release checklist, go/no-go.

## 5. Plan and testing

- [plan/timeline.md](plan/timeline.md): day by day, 2026-11-30 to 2026-12-24.
- [plan/scope.md](plan/scope.md): the only list of what v0.1.0 contains.
- [plan/tasks.md](plan/tasks.md): tasks T01-T36 with done-checks.
- [plan/status.md](plan/status.md): module status, updated daily.
- [plan/roadmap.md](plan/roadmap.md): after December, toward v1.0.
- [testing/compatibility-matrix.md](testing/compatibility-matrix.md): every target and OS, filled by the owner.
- [testing/test-plan-dec-20-24.md](testing/test-plan-dec-20-24.md): the testing week.

## 6. Decisions and RFCs

- [decisions.md](decisions.md): decision log D1-D35 and open items OPEN-1, OPEN-2.
- [rfcs/README.md](rfcs/README.md): RFC process; [0000-template.md](rfcs/0000-template.md).
- [adr/README.md](adr/README.md): architecture decision records ADR-0001 to ADR-0025.

## 7. Reference

| Page | What it is | Note |
|---|---|---|
| [prd/README.md](prd/README.md) | Product requirements (PRD v1.1) | Detailed reference; dated amendments point to D23-D35 |
| [nfr.md](nfr.md) | Non-functional requirements, REF-* configs | REF-* are examples, not targets (D23) |
| [risks.md](risks.md) | Risk register | Includes the December timeline risks |
| [research/README.md](research/README.md) | Phase 0 research, landscape, [improvements.md](research/improvements.md) | improvements.md is the evidence for D23-D35 |
| [spikes/README.md](spikes/README.md) | Risk spikes S1-S3 | Closed by plan checks from 2026-11-30 |
| [design-history/README.md](design-history/README.md) | Superseded drafts | History only |

## Owner

Santhosh maintains this documentation. Changes to scope, interfaces or decisions follow the
[RFC process](rfcs/README.md); see [GOVERNANCE.md](../GOVERNANCE.md).
