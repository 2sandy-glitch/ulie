# Context for Claude sessions

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

## What this is
ULIE (Universal LLM Inference Engine): Santhosh's from-scratch LLM inference engine in C++20.
Own kernels in CUDA C++ built for AMD with HIP, a CPU path everywhere, one binary, no Python at run
time. A learning project. The repo was renamed from `tinyserve` to `ulie`; do not use the old name in
public text (D24). Rules for any AI agent: [AGENTS.md](AGENTS.md).

## Phase: build (v0.1.0 to v0.6.0, D37)
- Development 2026-11-30 to 2026-12-17; buffer 2026-12-18..19; testing on his own hardware
  2026-12-20..24; go/no-go 2026-12-24.
- Scope: [docs/plan/scope.md](docs/plan/scope.md). Tasks with done-checks: [docs/plan/tasks.md](docs/plan/tasks.md).
  Progress: [docs/plan/status.md](docs/plan/status.md). Design: [docs/design/](docs/design/README.md).
- Decisions D1-D37: [docs/decisions.md](docs/decisions.md). Docs home: [docs/README.md](docs/README.md).

## How to work a task
1. Read the task in tasks.md and its module page in docs/design/modules/.
2. Teach first: a short plain-language note on the concept and a 2-3 question quiz.
3. Tests first: write the failing test against the locked goldens, then the code.
4. Run the done-check; update docs/plan/status.md and the module page if behaviour changed.
5. Report what was done, how it was tested, and what is left. Say plainly what failed.

## Rules
- **Locked goldens (D27):** only Santhosh changes `tests/golden/` and tolerances. Never loosen a
  test to get green.
- **Vendor isolation (D31):** CUDA/HIP/vendor code only in `src/backends/`.
- **Generality (D23):** nothing tied to one GPU, CPU or OS; detect at run time; fall back and log.
- **Doc freeze (D25):** no PRD growth. New rules become short decisions or RFCs.
- **RFC rule (D35):** interface change, new dependency or changed decision needs an RFC first.
- Honest numbers only: no invented measurements; report misses ([benchmarking](docs/developer-guide/benchmarking.md)).
- **Workflow ([workflow.md](docs/developer-guide/workflow.md)):** one branch per task
  (`feat/T07-...`) from `dev/dec-2026`, the latest code, and PRs target it; `main` gets
  `dev/dec-2026` at each version gate. Never push to `main` or `dev/dec-2026`; never merge, delete a branch, tag or
  force-push. Ask "commit?" and "push and open the PR?" and act only on Santhosh's yes. He merges.
  Merged branches are kept.
- **Commits:** one per task, scoped subject (`feat(loader): ...`), detailed body, `Task:` and
  `Verified:` lines, `Signed-off-by`. After T19, a `Co-Authored-By:` line for the AI assistant before
  Santhosh's `Signed-off-by` (D39); no `Introduced-by:`.
  Where a person is named, the name is Santhosh.
- **CI only when it matters:** run the local checks before every commit; never start CI yourself.
  CI runs at checkpoints, on `run-ci`-labelled PRs (build, CI, backends, kernels), on release
  tags, or when Santhosh starts it.
- Never store his GitHub token; he points to his token file at push time.
- Never use or mention any employer's code, products or data. Public models, datasets and papers
  only. Credit prior work.
- Plain English, short sentences, tables.

## Machines
- PC-1: NVIDIA RTX A4000 16 GB (Ampere sm_86). Main development GPU.
- PC-2: NVIDIA RTX 3050 6 GB (Ampere sm_86). Small-memory and fallback testing.
- Laptop: no GPU, 6-core CPU, ~14 GB RAM. All CPU work runs here.
- Multi-GPU (layer split, TP=2): free Kaggle 2x T4, because the two GPUs are in different PCs.
- No AMD card: AMD is compile-only, plus an optional short rented run.
- Ampere has BF16 and INT8 but no FP8 math, so FP8 KV is experimental on his GPUs.
- Proof points: Qwen3-14B INT4 on the A4000; a 4B-8B INT4 model with a stated context limit on
  the 3050 (model chosen by measured fit).
- 2026-12-20..24 testing: `ulie doctor`, `selftest` and `bench` per machine; results go into
  [the compatibility matrix](docs/testing/compatibility-matrix.md). Plan:
  [test plan](docs/testing/test-plan-dec-20-24.md).
