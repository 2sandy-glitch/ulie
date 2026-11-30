# Context for Claude sessions

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

## What this is
ULIE (Universal LLM Inference Engine): Santhosh's from-scratch LLM inference engine in C++20.
Own kernels in CUDA C++ built for AMD with HIP, a CPU path everywhere, one binary, no Python at run
time. A learning and portfolio project. Working repo name `tinyserve`; do not use that name in
public text (D24). Rules for any AI agent: [AGENTS.md](AGENTS.md).

## Phase: build (v0.1.0)
- Development 2026-11-30 to 2026-12-17; buffer 2026-12-18..19; testing on his own hardware
  2026-12-20..24; go/no-go 2026-12-24.
- Scope: [docs/plan/scope.md](docs/plan/scope.md). Tasks with done-checks: [docs/plan/tasks.md](docs/plan/tasks.md).
  Progress: [docs/plan/status.md](docs/plan/status.md). Design: [docs/design/](docs/design/README.md).
- Decisions D1-D35: [docs/decisions.md](docs/decisions.md). Docs home: [docs/README.md](docs/README.md).

## How to work a task
1. Read the task in tasks.md and its module page in docs/design/modules/.
2. Teach first: a short plain-language note on the concept and a 2-3 question quiz.
3. Tests first: write the failing test against the locked goldens, then the code.
4. Run the done-check; update docs/plan/status.md and the module page if behaviour changed.
5. Report what was done, how it was tested, and what is left. Say plainly what failed.

## Rules
- **Locked goldens (D27):** only Santhosh changes `tests/golden/` and tolerances. Never loosen a
  test to get green.
- **Vendor isolation (D31):** CUDA/HIP/vendor code only in `src/backends/` and `src/kernels/`.
- **Generality (D23):** nothing tied to one GPU, CPU or OS; detect at run time; fall back and log.
- **Doc freeze (D25):** no PRD growth. New rules become short decisions or RFCs.
- **RFC rule (D35):** interface change, new dependency or changed decision needs an RFC first.
- Honest numbers only: no invented measurements; report misses ([benchmarking](docs/developer-guide/benchmarking.md)).
- Commit and push only when Santhosh says so. One commit per task, plain professional message
  with a detailed body. No AI attribution (OPEN-1 default until he decides).
- Never store his GitHub token; he points to his token file at push time.
- Never use or mention any employer's code, products or data. Public models, datasets and papers
  only. Credit prior work.
- Plain English, short sentences, tables.

## Machines
- His laptop: no GPU, 6-core CPU, ~14 GB RAM. All CPU work runs here.
- GPU work: Kaggle T4 (development GPU only) or rented GPUs over SSH.
- 2026-12-20..24 testing: his own GPUs, CPUs and operating systems, using `ulie doctor`,
  `selftest` and `bench`; results go into [the compatibility matrix](docs/testing/compatibility-matrix.md).
