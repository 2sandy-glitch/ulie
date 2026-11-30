# Test plan: 2026-12-20 to 2026-12-24

**Owner:** Santhosh · **Status:** draft · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

Five days of testing on Santhosh's own machines, ending with a go/no-go decision for each version,
v0.1.0 to v0.6.0, on 2026-12-24. Development ends 2026-12-17; 2026-12-18 and 2026-12-19 are buffer
([plan/timeline.md](../plan/timeline.md)). Version contents: [plan/scope.md](../plan/scope.md).
No new features are added during the testing window, only fixes with tests.

## 1. Machines

Details and labels: [compatibility matrix](compatibility-matrix.md) section 3 and
[user-guide/hardware.md](../user-guide/hardware.md) section 5.

| Label | Hardware | Role in this window |
|---|---|---|
| `laptop` | 6-core CPU, ~14 GB RAM, no GPU, Linux | CPU backend, API features on CPU |
| `pc-1` | NVIDIA RTX A4000 16 GB (Ampere sm_86) | Main GPU: single-GPU features of every version, Qwen3-14B INT4 proof point, small MoE proof |
| `pc-2` | NVIDIA RTX 3050 6 GB (Ampere sm_86) | Small memory and fallback: fit checks, refusals, 4B-8B INT4 proof point |
| `kaggle-2xt4` | 2x NVIDIA T4 (Turing sm_75), free Kaggle notebook | Multi-GPU: layer split and TP=2 |
| (optional) rented AMD | Any AMD GPU from the build targets | Short standard run only, if done. Otherwise AMD stays build-only |

Both owned GPUs are Ampere: BF16 and INT8 work, FP8 math does not. FP8 KV is tested only as
experimental.

## 2. Which version is tested where

| Version | Features under test | laptop | pc-1 | pc-2 | kaggle-2xt4 |
|---|---|---|---|---|---|
| v0.1 | Qwen3, Qwen2.5, Llama 3; paged KV, scheduler, prefix cache, OpenAI API, test kit | Yes | Yes | Yes | Smoke run |
| v0.2 | Mistral (sliding window), int8 KV, CUDA graphs, `n` > 1, logprobs, Docker | Yes (no graphs) | Yes | int8 KV fit | n/a |
| v0.3 | INT4 (GPTQ, AWQ), GGUF (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K), FP8 KV (experimental) | GGUF on CPU | Yes; Qwen3-14B INT4 proof | 4B-8B INT4 proof | n/a |
| v0.4 | FlashInfer path, own FlashAttention-style prefill, overlap, radix prefix cache | Radix cache only | Yes | Fallback when a fast path does not fit | n/a |
| v0.5 | MoE (small proof in INT4), CPU-expert offload, layer split, TP=2 | MoE on CPU (small) | Small MoE proof, CPU-expert offload | n/a | Layer split, TP=2 |
| v0.6 | Structured outputs (JSON schema), tool calls, Anthropic Messages API, Responses API subset | Yes | Yes | n/a | n/a |

"n/a" means the machine adds nothing for that version. Exact models are fixed in section 3.

## 3. Before the window (by 2026-12-19)

| Item | Done-check |
|---|---|
| Release candidate artefacts for each version built by CI (CPU per OS; CUDA; HIP compile-only) | Archives and checksums exist |
| "Santhosh's machines" table filled in [compatibility-matrix.md](compatibility-matrix.md) | One row per machine, OS and driver filled |
| Models downloaded: Qwen3-0.6B (required everywhere), Qwen2.5-0.5B, Llama-3.2-1B, Mistral-7B-Instruct, Qwen3-14B INT4 (GPTQ or AWQ), one small GGUF set, OLMoE-1B-7B or Qwen1.5-MoE-A2.7B in INT4 | Folders present, revisions match the goldens |
| Model for `pc-2` chosen: a 4B-8B INT4 model, picked by measured fit with its context limit | Model and context limit written in [user-guide/models.md](../user-guide/models.md) |
| Kaggle notebook ready with the CUDA build and the multi-GPU test command | Notebook runs `ulie doctor` and sees both T4s |
| Drivers and runtimes recorded per machine | Versions in the machine table |

## 4. Standard run on every machine

Same steps everywhere, so results compare. Use the machine's label from the matrix and the version
under test, for example `0.3.0-rc.1`.

```sh
ulie --version
ulie doctor   --label <label> --output results/<version>/<label>.json
ulie selftest --label <label> --output results/<version>/<label>.json --suite full --model <qwen3-0.6b>
ulie selftest --label <label> --output results/<version>/<label>.json --mutants
ulie bench    --label <label> --output results/<version>/<label>.json --model <qwen3-0.6b>
```

Then a short server check:

1. `ulie serve --model <qwen3-0.6b>`; wait for `/ready` = 200.
2. One non-streaming and one streaming request to `/v1/chat/completions` and `/v1/completions`.
3. 8 parallel streaming requests; all complete; outputs match single-request greedy outputs.
4. `GET /metrics` returns metrics; `GET /health` returns 200.
5. Ctrl+C: server drains and exits with code 0.

Each device on the machine (CPU and every GPU) is tested with `--device` set explicitly.

## 5. Day by day

| Day | Machine | Steps | Pass criteria |
|---|---|---|---|
| **Sun 2026-12-20** | `laptop` (and the CPUs of `pc-1` and `pc-2`) | Standard run with `--device cpu`. v0.1 models; Mistral (v0.2); GGUF (v0.3); small MoE on CPU (v0.5); v0.6 API features: JSON-schema output, tool calls, Anthropic Messages, Responses subset | Exact greedy match vs goldens; schema-valid JSON every time; results JSON valid; server check passes |
| **Mon 2026-12-21** | `pc-1` | Standard run on the A4000. v0.1 and v0.2 features (graphs, int8 KV, `n` > 1, logprobs, Docker image). v0.3: INT4 GPTQ and AWQ, GGUF on GPU, FP8 KV (experimental). Qwen3-14B INT4 proof point | GPU greedy 100% except recorded near-ties; INT4 and int8 KV within their locked quality gates; no crash; fallbacks listed |
| **Tue 2026-12-22** | `pc-1`, then `kaggle-2xt4` | `pc-1`: v0.4 (FlashInfer path, own prefill, overlap, radix cache: same output on vs off), v0.5 small MoE proof and CPU-expert offload, v0.6 API features on GPU. Kaggle: layer split and TP=2 on Qwen3-0.6B and one larger model | Same as Monday; multi-GPU greedy output matches single-GPU output except recorded near-ties |
| **Wed 2026-12-23** | `pc-2`, then re-runs | `pc-2`: standard run; 4B-8B INT4 proof point at its stated context limit; model that does not fit (clear refusal, exit 5); forced fallback for each fast kernel; long prompt (4,096) with chunked prefill. Re-run failed cells with fix builds (`rc.2` if needed). Optional rented AMD standard run | Every edge case behaves as documented; fallbacks never crash |
| **Thu 2026-12-24** | none | Update the matrix and release notes; run the checklist in [releasing](../developer-guide/releasing.md); decide each version | See section 8 |

If a day's hardware is not available (for example no Kaggle GPU quota), move to the next item and
note it. Untested cells stay "untested"; they are not guessed.

## 6. Filing bugs

| Finding | Issue form | Label |
|---|---|---|
| Output differs from Hugging Face | Wrong output | `bug`, `correctness`, `release-blocker` |
| Crash, hang, refused start on a supported device | Bug report | `bug`, `release-blocker` if on a tested machine |
| Slower than expected, or fell back unexpectedly | Performance | `performance` |
| Build fails on an OS/toolchain | Bug report | `build` |

Every issue attaches the results JSON (or the `ulie doctor` part), the exact command and the log
lines. Forms are in `.github/ISSUE_TEMPLATE/`. A fix lands with a test that fails before the fix.
Each issue names the version it blocks.

## 7. Updating the matrix

- One results file per machine per release candidate in `results/<version>/`.
- Update each cell in [compatibility-matrix.md](compatibility-matrix.md) to pass, pass (fallbacks),
  fail or build-only, with a link to the results file or the issue.
- Update the [user-guide/models.md](../user-guide/models.md) "verified models" table, including the
  two proof points.
- Santhosh reviews every results file before commit (no host names, no personal data).

## 8. Go/no-go on 2026-12-24, per version

Each version is decided on its own, from v0.1.0 upwards. The gates are the release gates in
[releasing.md](../developer-guide/releasing.md) section 5, applied to that version's features:

| Gate | Go if |
|---|---|
| CPU correctness | Exact greedy match on `laptop` |
| GPU correctness | 100% greedy match except recorded near-ties on `pc-1` and `pc-2` |
| Version features | Every feature of the version passes on the machine named in section 2 |
| Robustness | No crash for a missing fast kernel; all documented refusals work |
| Test kit | Valid results JSON from every machine used |
| Server | Server check passes on `laptop` and one GPU |
| Blockers | No open `release-blocker` for this version |

Outcomes:

| Decision | Action |
|---|---|
| Go | Santhosh tags the version on the repository website; release notes list tested and untested targets |
| Go with experimental feature | The failing feature is marked experimental (off by default) with a known-issue note; the rest of the version passes; tag |
| No-go | The version is not tagged. Record why in [plan/status.md](../plan/status.md); set a new date; never weaken a correctness gate |

A version builds on the one before it. If a version is not tagged, later versions are not tagged
either until it is.
