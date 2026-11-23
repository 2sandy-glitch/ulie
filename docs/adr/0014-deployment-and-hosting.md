# ADR-0014: Deployment artefacts and project hosting

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Decision record | D19 in [../decisions.md](../decisions.md) (settles R11) |
| Supersedes / Amends | Raises Docker images from "Should" (pre-research drafts) to "Must" |

## Context
ULIE must run on a laptop, in a container and in Kubernetes (brief goal 3). The GPU driver is
the user's job; everything above it is ours
([deployment-and-environments](../research/domains/deployment-and-environments.md)). The owner has
no local GPU and a small budget. Kaggle and Colab cannot run Docker images, so images must be
tested on a cheap rented pod (RunPod L4 from $0.44/h, checked 2026-11-24). We also need a place
for code, CI, releases, images and GPU test runs.

## Decision drivers
- Install without admin rights (except the GPU driver).
- Docker is the common way to deploy; it must not be left to the end.
- Every artefact we ship must be tested on hardware we can afford.
- Near-zero hosting cost; no cloud account to babysit.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| Docker as "Should" (old drafts) | Less early work | Tends to slip to the end |
| **Docker first, concrete: CPU + CUDA images Must at the first serving milestone** | Matches industry practice; testable on RunPod | Image work during Phase 3 |
| Helm chart / operator / DRA driver in v1 | Looks complete | No value at this scale; GPU scheduling is solved by vendor device plugins |
| **K8s example manifest tested on kind** | Shows probes and K8s fit cheaply | Example only, CPU image only |
| Managed cloud service (hosted endpoint) | Real "production" demo | Ongoing cost and ops; not needed to prove the engine |
| **GitHub + GHCR + rented/free GPUs** | One account; free CPU CI on public repos | GPU runners on GitHub are paid, so GPU tests live elsewhere |

## Decision
**Artefacts**
- Native **tar.gz / zip** per backend: RPATH `$ORIGIN` on Linux, DLLs beside the exe on Windows,
  CPU variant chosen at start-up. SemVer and Keep a Changelog.
- **Docker images:** CPU and CUDA images are **Must** at Phase 3; a **ROCm** image when AMD lands
  (Phase 4). Multi-stage, non-root, `/health` and `/ready` probes, model mounted read-only.
- **Kubernetes:** an example Deployment + Service + probes, tested on **kind** with the CPU image,
  later (Phase 4-5). No Helm chart, operator or DRA in v1.

**Hosting**
| What | Where |
|---|---|
| Code, issues, CPU CI, releases + attestations | GitHub (repo still named `tinyserve`) |
| Container images | GitHub Container Registry (`ghcr.io`) |
| GPU development and tests | Kaggle T4 (free), RunPod / Vast.ai (rented 3090/4090/L4, MI300X), Modal (scheduled T4 jobs) |
| Managed cloud serving | None in v1 |

## Consequences
**Good**
- Users can unzip and run, or `docker run`, with no Python and no admin rights.
- One GitHub account covers code, CI, releases and images.

**Bad**
- Docker images need paid RunPod time to test (about $15-30 for Phase 3, per
  [recommended-stack](../research/recommended-stack.md)).
- K8s and Windows GPU are lighter-tested than Linux.

**Risks**
- The repo is private (D5); private repos get only limited free Actions minutes. Mitigation: make it public before heavy CI.
- GHCR pricing and limits are not covered by the research notes. Mitigation: check before the first image push.
- Rental prices move daily. Mitigation: record price and date with every benchmark.

## How we check it
| Check | Method | First milestone |
|---|---|---|
| tar/zip runs on a clean machine without admin rights | Manual test on Linux and Windows, CI smoke test | Phase 3 |
| CPU and CUDA images serve a request on a RunPod pod; run as non-root; probes work | Manual release test, results committed | Phase 3 |
| ROCm image passes the test suite on MI300X | Manual milestone run | Phase 4 |
| K8s example deploys on kind; probes pass | CI job or scripted test | Phase 4-5 |

## Links
- [deployment-and-environments](../research/domains/deployment-and-environments.md): packaging, containers, R11 options, testing targets
- [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md): releases, GPU CI cost
- [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md): CI and GPU test plan
- [recommended-stack](../research/recommended-stack.md): section 12 and "Backend plan by phase"
- [feasibility](../research/feasibility.md): phase 3 done-checks
