<!-- Read CONTRIBUTING.md first. One change per PR. -->

**Task:** T__ · **Branch:** `feat/T__-...`

## What

<!-- What this PR changes, in a few lines. Link the issue, task (docs/plan/tasks.md) or RFC. -->

## Why

<!-- The reason for the change. For a bug fix, the cause. -->

## Tests

<!-- New or changed tests, and the commands you ran. A bug fix needs a test that failed before this change. -->

- [ ] Tests added or updated, and they fail without this change
- [ ] Local checks pass (format, build, tests); output pasted below
- [ ] CI needed? (checkpoint, build/CI files, `src/backends/` or kernels) → Santhosh adds the `run-ci` label

## Hardware tested

| Backend | Device | OS | Result |
|---|---|---|---|
| cpu | | | |

## Checklist

- [ ] Goldens and tolerance tables in `tests/golden/` are untouched (or this is a separate golden PR approved by the maintainer)
- [ ] Vendor code (CUDA/HIP/vendor libraries) only in `src/backends/`
- [ ] No hard-coded device assumptions; unsupported fast paths fall back and log
- [ ] No new dependency or interface change, or an accepted RFC is linked
- [ ] `docs/plan/status.md` and the module page in `docs/design/` updated if needed
- [ ] `clang-format` applied to changed files
- [ ] Every commit has a DCO `Signed-off-by:` line
