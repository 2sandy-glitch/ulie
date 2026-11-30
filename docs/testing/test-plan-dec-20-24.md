# Test plan: 2026-12-20 to 2026-12-24

**Owner:** Santhosh · **Status:** draft · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Five days of testing on Santhosh's own hardware and OS matrix, ending with the v0.1.0 go/no-go
decision on 2026-12-24. Development ends 2026-12-17; 2026-12-18 and 2026-12-19 are buffer
([plan/timeline.md](../plan/timeline.md)). No new features are added during the testing window,
only fixes with tests.

## 1. Before the window (by 2026-12-19)

| Item | Done-check |
|---|---|
| Release candidate `v0.1.0-rc.1` artefacts built by CI (CPU per OS; CUDA; HIP) | Archives and checksums exist |
| "Santhosh's machines" table filled in [compatibility-matrix.md](compatibility-matrix.md) | One row per machine |
| Models downloaded on each machine: Qwen3-0.6B (required), Qwen2.5-0.5B and Llama-3.2-1B (if time) | Folders present, revisions match the goldens |
| Drivers and runtimes recorded per machine | Versions in the machine table |

## 2. Standard run on every machine

Same steps everywhere, so results compare. Use the machine's label from the matrix.

```sh
ulie --version
ulie doctor   --label <label> --output results/0.1.0-rc.1/<label>.json
ulie selftest --label <label> --output results/0.1.0-rc.1/<label>.json --suite full --model <qwen3-0.6b>
ulie selftest --label <label> --output results/0.1.0-rc.1/<label>.json --mutants
ulie bench    --label <label> --output results/0.1.0-rc.1/<label>.json --model <qwen3-0.6b>
```

Then a short server check:

1. `ulie serve --model <qwen3-0.6b>`; wait for `/ready` = 200.
2. One non-streaming and one streaming request to `/v1/chat/completions` and `/v1/completions`.
3. 8 parallel streaming requests; all complete; outputs match single-request greedy outputs.
4. `GET /metrics` returns metrics; `GET /health` returns 200.
5. Ctrl+C: server drains and exits with code 0.

Each device on the machine (CPU and every GPU) is tested with `--device` set explicitly.

## 3. Day by day

| Day | Focus | Steps | Pass criteria |
|---|---|---|---|
| **Sun 2026-12-20** | CPU on every OS | Standard run with `--device cpu` on each machine and OS (Linux, Windows, macOS, WSL2 where present) | Exact greedy match vs goldens; results JSON valid; server check passes |
| **Mon 2026-12-21** | NVIDIA GPUs | Standard run on each NVIDIA GPU, Linux first, then Windows and WSL2 | GPU greedy 100% except recorded near-ties; no crash; fallbacks listed |
| **Tue 2026-12-22** | AMD GPUs and APU | Standard run on each AMD device available | Same as NVIDIA. If HIP does not run on an OS, record "fail" with the reason |
| **Wed 2026-12-23** | Fixes and re-runs; edge cases | Re-run failed cells with fix builds (`rc.2` if needed). Edge cases: model that does not fit (clear refusal, exit 5); BF16 model on a GPU without BF16 (clear refusal or `auto` to FP16); forced fallback for each fast kernel; long prompt (4,096) with chunked prefill; prefix cache on vs off gives the same output | Every edge case behaves as documented |
| **Thu 2026-12-24** | Go/no-go | Update the matrix and release notes; run the checklist in [releasing](../developer-guide/releasing.md); decide | See section 6 |

If a day's hardware is not available, move to the next item and note it. Untested cells stay
"untested"; they are not guessed.

## 4. Filing bugs

| Finding | Issue form | Label |
|---|---|---|
| Output differs from Hugging Face | Wrong output | `bug`, `correctness`, `release-blocker` |
| Crash, hang, refused start on a supported device | Bug report | `bug`, `release-blocker` if on a listed v0.1.0 target |
| Slower than expected, or fell back unexpectedly | Performance | `performance` |
| Build fails on an OS/toolchain | Bug report | `build` |

Every issue attaches the results JSON (or the `ulie doctor` part), the exact command and the log
lines. Forms are in `.github/ISSUE_TEMPLATE/`. A fix lands with a test that fails before the fix.

## 5. Updating the matrix

- One results file per machine per release candidate in `results/0.1.0-rc.N/`.
- Update each cell in [compatibility-matrix.md](compatibility-matrix.md) to pass, pass (fallbacks),
  fail or build-only, with a link to the results file or the issue.
- Update [user-guide/models.md](../user-guide/models.md) "verified models" table.
- Santhosh reviews every results file before commit (no host names, no personal data).

## 6. Go/no-go on 2026-12-24

The criteria are the release gates in [releasing.md](../developer-guide/releasing.md) section 5.
Summary:

| Gate | Go if |
|---|---|
| CPU correctness | Exact greedy match on every OS tested |
| GPU correctness | 100% greedy match except recorded near-ties on every GPU tested |
| Robustness | No crash for a missing fast kernel; all documented refusals work |
| Test kit | Valid results JSON from every machine |
| Server | Server check passes on at least Linux CPU and one GPU |
| Blockers | No open `release-blocker` |

Outcomes:

| Decision | Action |
|---|---|
| Go | Santhosh tags `v0.1.0` on the repository website; release notes list tested and untested targets |
| Go with cuts | Drop the failing backend or OS artefact from the release and list it as known issue; tag |
| No-go | Record why in [plan/status.md](../plan/status.md); set a new date; never weaken a correctness gate |
