# Workflow: branches, commits, CI and who does what

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

How every change reaches `dev/dec-2026` and then `main`. Santhosh is the only maintainer: he approves every commit and
push, merges every pull request and creates every tag. AI agents prepare the work.

## 1. Branches

| Rule | Detail |
|---|---|
| `dev/dec-2026` | The December integration branch and the **latest code** (Santhosh, 2026-12-04). Every task pull request targets it. Always builds and passes the local checks. Nobody pushes to it directly; changes arrive only by a merged pull request |
| `main` | The stable branch. Santhosh merges `dev/dec-2026` into it when a version gate passes; release tags come from it. Nobody pushes to it directly |
| One branch per task | Created from the latest `dev/dec-2026` (stacked on the previous task branch while that one is still in review). Its pull request targets `dev/dec-2026` |
| Names | `feat/T07-safetensors-reader`, `fix/<what>`, `docs/<what>`, `ci/<what>`, `chore/<what>`. Task branches start with the task ID |
| After merge | **Branches are kept, never deleted.** They are the record of each task |
| Rewrites | No force-push to `main` or `dev/dec-2026`. No rebase of a branch after its pull request is open, unless Santhosh asks |

GitHub does not enforce branch protection on a private repo on the free plan. Until the repo is
public or on a paid plan, "never push to `main` or `dev/dec-2026`" is a rule everyone follows, not a setting.

## 2. The flow for one task

| Step | Who | What |
|---|---|---|
| 1 | AI | Create the task branch from `dev/dec-2026` |
| 2 | AI | Learn note and short quiz, then tests (failing), then code, then docs and [status.md](../plan/status.md) |
| 3 | AI | Run the local checks (section 4) and show the real command output |
| 4 | AI → Santhosh | Ask: "commit?" |
| 5 | AI | Commit only after Santhosh says yes (section 3) |
| 6 | AI → Santhosh | Ask: "push and open the pull request?" |
| 7 | AI | Push the branch only after Santhosh says yes, and write the filled-in pull request description (task, what, why, real test output, hardware, ticked checklist) for him to paste. The pull request targets `dev/dec-2026` |
| 8 | Santhosh | Decide whether CI runs for this pull request (section 5) |
| 9 | Santhosh | Review the pull request on GitHub and press **Merge** ("Create a merge commit", never squash or rebase, so the small signed commits and stacked branches stay intact). The AI may merge only when Santhosh explicitly asks, in task order |
| 10 | AI | Switch to `dev/dec-2026`, pull, and start the next task. The merged branch stays |

## 3. Commit messages

One commit per task. Scoped subject line, plain professional body. Commits after T19 (from T20 on, plus T14,
T15 and T18 when they are committed) end with a `Co-Authored-By:` line for the AI assistant, then
Santhosh's `Signed-off-by:` (D39). Commits up to T19 keep their history without it. No
`Introduced-by:` line. Where a person must be named, the name is **Santhosh**.

**Feature or task:**
```
feat(<module>): <what it does, in plain words>

<2-6 lines: what changed and why, the main design choice, what is left>

Task:     T07
Verified: <command> -> <short real output>
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Signed-off-by: Santhosh <email from his git config>
```

**Fix:**
```
fix(<module>): <what was broken, in plain words>

What broke:  <symptom and exact error>
Reproduce:   <command or input that triggers it>
Root cause:  <the real reason>
Why missed:  <which test or check should have caught it>
Fix:         <what changed and why it removes the cause>
Prevention:  <new test or guard>
Verified:    <command> -> <short real output>
Signed-off-by: Santhosh <email from his git config>
```

Scopes are module names (`core`, `loader`, `kv_cache`, `scheduler`, `kernels`, ...) or `docs`, `ci`,
`build`. `Signed-off-by` comes from `git commit -s` with Santhosh's git identity.

## 4. Local checks (every commit)

CI is not run on every commit. Every commit is checked locally before Santhosh is asked to commit:

| Check | Command (from T01) |
|---|---|
| Format | `make format-check` |
| Build, unit and golden tests | `make test` (uses `PRESET=cpu`) |
| Sanitizers, when the task touches memory, threads or parsers | `make asan` and `make tsan` |
| Guards: vendor isolation (D31) and golden lock (D27) | `make guards` |
| GPU compile, when the task touches `src/backends/` | `make build PRESET=cuda` or `make build PRESET=hip` (needs the CUDA or ROCm toolkit), or rely on CI with the `run-ci` label |

Any of the CPU checks can run in the pinned developer image with `IN_DOCKER=1` (for example
`make test IN_DOCKER=1`; build the image once with `make build-image`). The image has no GPU
toolchains. On Windows, use the preset commands in [building.md](building.md#2-quick-start).

The real output goes into the commit's `Verified:` line and the pull request.

**Pre-commit hook.** Run `make hooks` once per clone. It copies
[scripts/hooks/pre-commit](../../scripts/hooks/pre-commit) into `.git/hooks/` (git config is not
changed). On every commit it checks the staged changes: vendor isolation, golden lock and
clang-format on staged C/C++ files. Because CI runs only on demand (section 5), this hook is the
everyday guard. A staged change under `tests/golden/` is blocked unless Santhosh commits with
`ULIE_GOLDEN_OK=1`. AI agents never set `ULIE_GOLDEN_OK` and never use `--no-verify`.

**Golden approval in CI.** The CI `guards` job fails a pull request that changes `tests/golden/`
unless it has the `golden-approved` label. Only Santhosh adds that label; adding it to a
CI-labelled pull request re-runs CI.

## 5. CI: only when it matters

CI (GitHub Actions) does **not** run on every push or every pull request. It runs only in these
cases:

| When | How it starts |
|---|---|
| A checkpoint is reached (CP0 ... CP5) | Santhosh starts it on the pull request that closes the checkpoint |
| A change touches the build system, CI files, `src/backends/` or the GPU kernels | Santhosh adds the `run-ci` label to the pull request |
| A release candidate or release tag (`v*`) | Starts by itself on the tag |
| Santhosh asks for it | **Run workflow** button (manual dispatch) |

Why: private-repo CI minutes are limited (Windows runners count 2x and macOS 10x), and the local
checks in section 4 cover the normal case. CI jobs, when they run: format check, guards (vendor isolation, golden lock), Linux CPU build and tests, sanitizers, CUDA and HIP compile-only, golden tests; Windows x64 CPU builds only at checkpoints and releases.
For now CI covers **Linux and Windows x64 only** (Santhosh, 2026-11-30). macOS and arm64 runners are
off until the repository variables `ULIE_MACOS_RUNNERS` / `ULIE_ARM_RUNNERS` are set to `true`.

## 6. Tags and releases

Santhosh creates tags and releases on the GitHub site, from `main` only. The AI prepares the
release notes, the CHANGELOG entry and the checklist in [releasing.md](releasing.md), and gives
him the exact steps.

## 7. Who does what

| AI agent | Santhosh |
|---|---|
| Create task branches | Approve every commit ("commit") |
| Learn note, quiz, tests, code, docs, status | Approve every push ("push") |
| Run the local checks and show real output | Decide when CI runs (`run-ci` label, Run workflow button) |
| Write commit messages and pull request text | Review and **merge** pull requests on GitHub |
| Open the pull request after "push" | Create tags and releases on the GitHub site |
| Fix problems found by review or CI on the same branch | Change locked goldens and tolerances (only he may) |
| Keep [status.md](../plan/status.md) current | Decide OPEN items, scope cuts and RFCs |
| | Run the test kit on his own machines (2026-12-20..24) and decide go/no-go |

**An AI agent never:** pushes to `main` or `dev/dec-2026`, merges, deletes a branch, tags, force-pushes, commits or
pushes without being told, starts CI on its own, or edits goldens.
