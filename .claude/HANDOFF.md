# Handoff for the next Claude session (2026-12-11)

Read [CLAUDE.md](../CLAUDE.md) and [AGENTS.md](../AGENTS.md) first. This file records the state of
T25-T28 and decisions made in chat that are not written down elsewhere.

## Branch state

| Task | Branch | State | Next step |
|---|---|---|---|
| T25 GPU forward | `feat/T25-gpu-forward` | pushed, 7 commits (tip b347109) | Santhosh opens the PR; merge order #36 (T23), #37 (T24), then T25 |
| T27 GPU fallback | `feat/T27-gpu-fallback` | pushed (19249b0) | PR after T25 |
| T28 selftest | local worktree only | code done, **not committed** | see "T28 gaps" |
| T26 GPU targets | local worktree only | agent draft, **unreviewed, never built** | review file by file or redo |
| T29 | - | not started | scope not yet discussed |

## Gate order (v0.1.0, T34)
T27 -> T26 and T28 side by side -> T29 -> CI (only with Santhosh's OK) -> T34.
The 11-12 Dec gate date has slipped; Santhosh knows.

## T26 (draft)
- Goal: CI compiles the full CUDA list (sm_75..sm_120 + PTX) and the HIP list (gfx90a, gfx942,
  gfx1030, gfx1100, gfx1151); a per-kernel resource report (registers, spills, shared memory,
  occupancy); CI fails when spills pass a set limit.
- Draft touched: `.github/workflows/ci.yml`, `CMakeLists.txt`, `Makefile`, both backend
  `CMakeLists.txt`, `tests/CMakeLists.txt`; added `cmake/gpu_resource_limits.json`,
  `scripts/gpu_block_sizes.json`, `scripts/gpu_resource_report.py`, `tests/tools/`.
- Nothing in it is verified. Treat it as a starting point only.

## T28 gaps (beyond: full suites, CPU-only build, format check and docs not run)
- No attention kernels in the kernel grid; attention is checked only through goldens.
- CPU embedding, RoPE and argmax report "skipped" (scalar reference is their only CPU kernel).
- `--mutants` not built (`mutants: null`); bench section always null.
- Golden checks: `max_error` null, logit error not reported.
- `git_commit` is "unknown" when built from a copy without `.git`.
- Built only at sm_86; HIP not compiled; smoke tests not run; no PR text yet.
- Passed: testkit tests 10/10, selftest command tests 3/3, `ulie selftest` on tiny-qwen3 +
  qwen3-0.6b: 22 passed, 0 failed, 3 skipped, exit 0.

## Known test hole
Ignoring the attention-kernel switch (decode vs tiled) is not caught by any test. No issue filed yet.

## GPU build host (gpu1)
Host and user come from Santhosh; work only in the ULIE folder there. Shared machine: use `nice`,
`-j12`..`-j16`, kill only your own processes by PID, never `pkill -f`, never touch other projects
or containers, never copy the GitHub token there.

```
# from the laptop
rsync -rlp --checksum --delete --exclude '/build/' --exclude '/.git' --exclude '/tests/golden/' \
  ~/ulie-TNN/ <gpu1>:<ULIE>/tNN/
rsync -rLp --checksum --delete <goldens>/ <gpu1>:<ULIE>/tNN/tests/golden/
# on gpu1
source <ULIE>/toolchain/env.sh                    # CUDA nvcc, cmake, ninja
export HF_HOME=<ULIE>/hf-cache PATH=$HOME/.local/bin:$PATH   # before configure
cmake --preset cuda    # add -DCMAKE_CUDA_ARCHITECTURES=86 for a fast local build
cmake --preset cpu
nice cmake --build build/cuda -j16
cd build/cuda && ctest -LE golden -j12 && ctest -L sdk && ./tests/ulie_gpu_golden_tests
```
- Never use rsync `-t`: ninja then misses changed files.
- Export `HF_HOME` before `cmake --preset`, or the SDK tests skip (the model glob is fixed at configure).
- One-time real-model check: `ULIE_GOLDEN_EXTRA=<ULIE>/ref/out/qwen2.5-3b` (Qwen2.5-3B FP32).
  It is not a locked golden.

## Working rules agreed in chat
- Heavy builds and tests on gpu1, not the laptop (laptop: at most `-j2`/`-j3` with `nice`).
- Ask before any CI run.
- Every blocker or later fix becomes a GitHub issue (check existing first). Open: #43, #44, #45, #46.
- After each task, add a learning note in Santhosh's local learning guide.

## Not found
The "what ULIE should improve to be production-grade" research was never saved in a file.
