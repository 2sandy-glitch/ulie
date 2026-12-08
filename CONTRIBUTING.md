# Contributing to ULIE

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Thank you for helping. ULIE is a one-maintainer project in active development. The repository is private
for now ([OPEN-2](docs/decisions.md)). These rules apply to every change, from people and from AI coding
agents ([AGENTS.md](AGENTS.md)).

## 1. Before you start

| Step | Why |
|---|---|
| Search open issues and PRs | Avoid duplicate work |
| For a bug, open an issue with a way to reproduce it | We fix what we can reproduce |
| For a larger change, check if it needs an RFC (section 5) | Interfaces and decisions change only through RFCs |
| Read the [developer guide](docs/developer-guide/README.md) | Build, test and layout rules live there |
| Check [docs/plan/status.md](docs/plan/status.md) | Shows which module is being built and by when |

New contributors: keep one open PR at a time. Do not send PRs that only fix typos or formatting.

## 2. Build and test

Do not repeat build steps here; follow the guides.

| Topic | Where |
|---|---|
| Prerequisites per OS and backend, CMake presets | [docs/developer-guide/building.md](docs/developer-guide/building.md) |
| Test levels, oracles, CI vs owner machines | [docs/developer-guide/testing.md](docs/developer-guide/testing.md) |
| `ulie doctor`, `selftest`, `bench` | [docs/developer-guide/test-kit.md](docs/developer-guide/test-kit.md) |
| C++ rules and formatting | [docs/developer-guide/coding-standards.md](docs/developer-guide/coding-standards.md) |
| Source tree | [docs/developer-guide/repository-layout.md](docs/developer-guide/repository-layout.md) |

Run `clang-format` on changed files (the config is [.clang-format](.clang-format)). Run the CPU test suite
locally before you open a PR. Run `make hooks` once to install the pre-commit guards (vendor isolation, golden lock, format).

## 3. Rules for changes

1. **Tests first.** New behaviour comes with tests. A bug fix comes with a test that fails before the fix
   and passes after it.
2. **Locked goldens ([D27](docs/decisions.md)).** Files under `tests/golden/` (reference outputs and
   tolerance tables) change only with Santhosh's approval, in a separate PR that explains why. Never
   loosen a tolerance to make a test pass. Never edit a golden and code in the same PR.
3. **One change per PR.** Keep unrelated fixes apart. Aim for about 400 changed lines, not counting tests
   and goldens. A new model or kernel starts with the CPU path; GPU paths follow in later PRs.
4. **Generality ([D23](docs/decisions.md)).** Nothing may be tied to one GPU, CPU or OS. Detect hardware
   features at run time. If a fast path does not support a device, fall back to the next implementation
   and log it. Never crash for lack of a fast kernel.
5. **Vendor isolation ([D31](docs/decisions.md)).** CUDA, HIP and vendor library headers and calls go only
   in `src/backends/`. Warp size is a compile-time constant; lane masks are 64-bit on HIP.
   Kernel code is written once in CUDA C++ and must also build with HIP.
6. **Dependencies.** A new third-party dependency needs an RFC. Approved ones are pinned with FetchContent
   (see [third_party/README.md](third_party/README.md)).
7. **No measured numbers without data.** Performance claims need the `ulie bench` results JSON and the
   machine details. Report misses too.
8. **Docs move with code.** Update the module page under [docs/design/](docs/design/README.md) when you
   change how a module works, and update [docs/plan/status.md](docs/plan/status.md) when you finish a task.

## 4. Commits and sign-off

- **Subject:** plain and professional, imperative mood, at most 72 characters, optionally prefixed by the
  module (`kv: add block reference counts`).
- **Body:** what changed, why, how it was tested, and any trade-off or known gap. Wrap at 72 columns.
- **One logical step per commit.** Squash fix-up commits before review.
- **Templates:** feature and fix message formats are in [workflow.md](docs/developer-guide/workflow.md#3-commit-messages).
  Add a `Task:` line for task work. Do not add `Introduced-by:`. Disclose AI help with a `Co-Authored-By:` line (D39).
- **DCO sign-off.** Every commit carries a `Signed-off-by:` line (`git commit -s`). By adding it you
  certify the [Developer Certificate of Origin 1.1](https://developercertificate.org/): you wrote the
  change or have the right to submit it under Apache-2.0. ULIE uses DCO, not a CLA.

## 5. Design changes: RFCs ([D35](docs/decisions.md))

Write an RFC in [docs/rfcs/](docs/rfcs/README.md) before you code when a change:

- changes a public or module interface (C++ headers in `include/ulie/`, HTTP API, CLI, results JSON);
- adds a third-party dependency; or
- changes or reverses a recorded decision (D-number or ADR).

Santhosh reviews every RFC. When it is accepted, the outcome is recorded as an ADR in
[docs/adr/](docs/adr/) and a line in [docs/decisions.md](docs/decisions.md). Bug fixes, tests,
docs and internal refactors do not need an RFC.

## 6. Review and merge

- Work happens on one branch per task (`feat/T07-...`, `fix/...`); pull requests target `dev/dec-2026` (the latest code); nobody pushes to `main` or `dev/dec-2026`. Merged
  branches are kept. Full flow: [workflow.md](docs/developer-guide/workflow.md).
- Every commit passes the local checks (format, build, tests). CI runs only when it matters:
  checkpoints, build/CI/backend/kernel changes (`run-ci` label), release tags, or when Santhosh
  starts it. When CI runs, it must be green before merge.
- Santhosh reviews every PR. Core code (block pool, scheduler, kernels, sampler, engine loop) gets a
  line-by-line review and a written "why" in the PR. Plumbing may merge on passing local checks plus a skim.
- GPU jobs never run on a PR from a fork until the maintainer approves that exact commit.
- Santhosh merges every PR; PRs are merged with a merge commit (never squashed, so each
  small signed commit is kept) and the branch is kept. The maintainer may close a PR that ignores this guide, duplicates other work,
  or does not fit the architecture.

## 7. AI assistance

AI coding agents write much of ULIE's code, against tests and goldens that are locked first. The rules:

- **Accountability.** Santhosh reviews and is accountable for every change that is merged, whoever or
  whatever wrote it. A contributor who uses AI tools is responsible for understanding and defending
  every line they submit.
- **No agent-only PRs.** A person must read, run and explain the change. Bulk or automated PRs are closed.
- **Disclosure ([D39](docs/decisions.md)).** AI assistance is disclosed with a `Co-Authored-By:` line,
  followed by the accountable person's `Signed-off-by:`. This matches 2026 norms in public projects
  (for example llama.cpp, LLVM and the Linux kernel).
- Agents follow [AGENTS.md](AGENTS.md).

## 8. Reporting problems

| Problem | How |
|---|---|
| Bug or crash | [Bug report form](.github/ISSUE_TEMPLATE/bug-report.yml) |
| Output differs from Hugging Face | [Wrong output form](.github/ISSUE_TEMPLATE/wrong-output.yml) |
| Slower than expected | [Performance form](.github/ISSUE_TEMPLATE/performance.yml) with `ulie bench` JSON |
| Results from your machine | [Hardware report form](.github/ISSUE_TEMPLATE/hardware-report.yml) |
| Idea or new feature | [Feature request form](.github/ISSUE_TEMPLATE/feature-request.yml) |
| Security issue | Do not open an issue. See [SECURITY.md](SECURITY.md) |

Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md). How decisions are made is in
[GOVERNANCE.md](GOVERNANCE.md).
