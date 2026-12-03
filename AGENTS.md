# Rules for AI coding agents

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

These rules apply to any AI coding agent working in this repository. The full rules are in
[CONTRIBUTING.md](CONTRIBUTING.md) and the [developer guide](docs/developer-guide/README.md).

1. **Read first.** [docs/plan/tasks.md](docs/plan/tasks.md) for your task and its done-check,
   [docs/plan/status.md](docs/plan/status.md), and the module page in [docs/design/](docs/design/README.md).
2. **Tests before code.** Write or extend the test, see it fail, then write the code.
3. **Never edit goldens.** Files in `tests/golden/` and tolerance tables are locked ([D27](docs/decisions.md)).
   Never loosen a tolerance or skip a test to get green. If a golden looks wrong, stop and report it.
4. **Vendor isolation ([D31](docs/decisions.md)).** CUDA/HIP/vendor headers and calls only in
   `src/backends/`. Kernels must build with both nvcc and hipcc.
5. **Generality ([D23](docs/decisions.md)).** No code tied to one GPU, CPU or OS. Detect features at run
   time. Unsupported fast path: fall back to the next implementation and log it. Never crash for it.
6. **Small changes.** One task per change, about 400 lines excluding tests. No drive-by refactors.
7. **No new dependencies or interface changes** without an accepted RFC ([docs/rfcs/](docs/rfcs/README.md)).
8. **No invented numbers.** Report only what you measured, with the machine. Report failures and misses.
9. **No commits, pushes, merges, tags, branch deletions or git config changes** unless Santhosh tells
   you to. Work on a task branch (`feat/T07-...`), never on `main` or `dev/dec-2026`. Run the local checks before asking
   to commit; never start CI yourself. Flow and commit format: [workflow.md](docs/developer-guide/workflow.md).
   No `Introduced-by:` line. Commits after T19 carry a `Co-Authored-By:` line for the AI assistant, then Santhosh's `Signed-off-by` (D39). Never store tokens or secrets.
10. **Update [docs/plan/status.md](docs/plan/status.md)** when a task's done-check passes, and the module page
    if behaviour changed.
11. **Code style.** C++20, RAII, no exceptions across the C ABI, `clang-format` clean
    ([coding standards](docs/developer-guide/coding-standards.md)).
12. **Accountability.** Santhosh reviews every change and is accountable for it. Explain what you did,
    why, how you tested it, and what is left. Say plainly when something is not done.
