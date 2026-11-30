# Spike S3: paged KV block manager + token-budget scheduler on CPU

| Field | Value |
|---|---|
| Status | **PASS** (2026-11-27). All checks run on the laptop CPU; owner review pending |
| Owner | Project owner |
| Written | 2026-11-26 |
| Code | [spikes/s3-paged-scheduler/](../../spikes/s3-paged-scheduler/README.md) |
| Plan entry | [plan/milestones.md §4](../design-history/milestones.md#4-spike-gates), epic E0.5 |
| Feeds | [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md), FR-S11, FR-S13 in [PRD](../prd/functional-requirements.md), M3 epics E3.1 and E3.2 |

## 1. Question

Do a paged KV block manager and a token-budget scheduler keep greedy output **exactly the
same** as Hugging Face `transformers`, and do they give real throughput gains?

"Paged" means K/V live in fixed-size blocks from one pool, found through a per-request block
table. "Token budget" means each step computes at most N tokens in total, mixing decodes and
pieces of prompts (chunked prefill), as in vLLM V1
([scheduling-and-batching](../research/domains/scheduling-and-batching.md)).

## 2. Why (the risk)

| Risk | What it says | What this spike shows |
|---|---|---|
| [RK-01](../risks.md) | Scheduler and KV bookkeeping bugs give silently wrong output or leak blocks | The **algorithm** is right: block tables, chunk boundaries, recompute preemption and freeing. It does **not** show the C++ memory bugs (use-after-free, int32 overflow); that is ASan/UBSan + trace replay at M3 start |
| [RK-17](../risks.md) | HF match tests are flaky or use the wrong tolerance | On CPU FP32, exact token match with HF is possible, and when it is not, the top-1/top-2 logit gap explains why |
| [RK-33](../risks.md) | Planning docs contradict each other | This page follows plan/milestones.md §4, which owns the S3 definition |

Risks.md demotes S3 to a task whose Python engine becomes the **reference oracle and trace
generator** for the C++ trace-replay suite (FR-S13). So the spike also writes trace files.

## 3. Time-box

| Part | Budget | Used |
|---|---|---|
| Engine, fake runner, checks | 2 days | Done (agent-written; owner review pending) |
| Paged Llama forward vs HF | 1 day | Done |
| Owner review and explain-back | 1 day | Not yet |
| Total | 4 days (plan: "time-boxed to 4 days") | |

## 4. Method

| Piece | What it does |
|---|---|
| `BlockManager` | Fixed pool of blocks, a free list, ref counts, one block table per request. `allocate_slots` is all or nothing. `check_invariants` after every step: free + owned = total, no block owned twice, ref counts match |
| `Scheduler` | One token budget per step. Running requests first (decodes and part-done prompts), then waiting ones. A prompt bigger than the budget is chunked. Out of blocks: preempt the **last** running request (FCFS), drop all its KV, put it at the front of the queue, recompute later |
| Fake runner | Writes each token id into the slot the block table gives, reads the whole prefix back through the table, and "samples" a CRC32 hash of it. Any wrong slot changes the output |
| Mutants | Plants 4 known bugs one at a time: block index off by one, leaked blocks, stale `num_computed` after preemption, double free. The fake check must catch each |
| Timed fake runner | Simulated step time = fixed cost + per-token cost (assumed 5 ms + 0.02 ms/token, not measured). Measures how well the scheduler turns batching into throughput, independent of this laptop |
| Paged Llama | A Llama forward pass that borrows HF weights, flattens all requests of a step into one token batch, writes K/V into a **NaN-filled** paged pool and reads it back through the block table. Reference: HF `generate`-style greedy loop with its own KV cache, batch 1, FP32, eager attention |
| Trace writer | Fuzzed traces (config, requests, every step plan, outputs) as JSONL for the C++ replayer |

Correctness runs 12 mixed requests (prompt 1-90 tokens, 1-24 new tokens, arrivals over 8 steps)
through 5 configs chosen to force every path: roomy pool, budget 8 (every prompt chunked),
tight pool with block size 4 (preemption), block size 64 with the tightest pool, block size 1
with an odd budget.

**Timing note.** The plan says S3 runs after E1.6 (the M1 CPU forward pass). This spike ran
earlier by borrowing HF's weights and layers in Python (`paged_llama.py`), so it does not need
E1.6. When E1.6 lands, the C++ forward pass should be checked against the same trace files;
that is part of the FR-S13 trace-replay work, not of this spike.

## 5. Pass / fail

From plan/milestones.md §4. All three must pass.

| Part | Pass when | Check |
|---|---|---|
| (a) Correctness | Tiny random Llama-layout model: greedy output with paging + continuous batching + chunked prefill + recompute preemption is **token-identical** to HF for every request in every config; at least one config preempts and one chunks | `correctness` |
| (b) Gains | Fake runner: 32 requests batched give **≥ 3x** the throughput of one at a time; 1 request alone under the batching config is **≤ 5%** slower; outputs the same both ways | `fake-speed` |
| (c) Invariants | Block accounting holds after **every** step of a fuzzed trace (40 trials x 50 requests); 0 output mismatches; preemption, chunking and mixed steps all happen | `fake` |
| Test strength (extra) | All 4 planted bugs caught | `mutants` |
| Real CPU gain (extra, not gating) | SmolLM2-135M shape, random weights: continuous ≥ 1.5x sequential wall-clock throughput, same outputs | `throughput` |

If it fails: redesign the scheduler-to-KV interface (FR-S11) on CPU before any GPU rental, and
write down what was wrong (plan/milestones.md §4).

## 6. Hardware

| Item | Value |
|---|---|
| Machine | Owner laptop. `lscpu`: AMD Ryzen 7 7735HS, 8 cores / 16 threads (CLAUDE.md says "6-core"; the spike records what the OS reports) |
| GPU | None needed |
| Software | Python 3.14.4 (system) for the pure-Python checks; Python 3.12 venv with CPU `torch` 2.9.1 and `transformers` 4.57.3 for the model checks |
| Cost | $0 |

## 7. How to run

Laptop or any Linux box, no GPU:

```bash
cd ~/tinyserve/spikes/s3-paged-scheduler

# (b), (c) and the mutants: Python only
python3 run_spike.py fake
python3 run_spike.py mutants
python3 run_spike.py fake-speed

# (a) and the CPU throughput check: CPU torch in a local venv (git-ignored)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match "torch==2.9.1" "transformers==4.57.3"
.venv/bin/python run_spike.py correctness
.venv/bin/python run_spike.py throughput --requests 16

# Optional: real SmolLM2 weights (downloads ~257 MiB into ~/.cache/huggingface)
.venv/bin/python run_spike.py correctness --hf-model HuggingFaceTB/SmolLM2-135M

# Trace files for the C++ replayer (FR-S13)
python3 run_spike.py trace --out traces/s3_seed1.jsonl
```

Kaggle (optional, if the laptop is busy; CPU session is enough):

```python
!git clone <your private repo URL> tinyserve   # or upload spikes/s3-paged-scheduler as a dataset
%cd tinyserve/spikes/s3-paged-scheduler
!pip -q install "transformers==4.57.3"         # Kaggle images already have torch
!python run_spike.py all --requests 16 --json s3_kaggle.json
```

## 8. Results

All runs on 2026-11-26/27 on the owner laptop (AMD Ryzen 7 7735HS, 16 logical CPUs), seed 1
unless stated. Real output, copied from the terminal. No GPU was used or needed.

### Verdicts

| Check | Gate part | Result | Key numbers |
|---|---|---|---|
| `fake` | (c) | **PASS** | 40 trials, 2000 requests, 0 mismatches, invariants held after every step; 1346 preemptions, 53970 chunked-prefill steps, 9325 mixed steps. 1.9 s |
| `mutants` | extra | **PASS** | 4/4 planted bugs caught (2 by output mismatch, 2 by the invariant check) |
| `fake-speed` | (b) | **PASS** | 24.12x speedup (need ≥ 3x); 1-request slowdown 0.00% (need ≤ 5%); outputs identical |
| `correctness` (tiny random Llama) | (a) | **PASS** | 12/12 token-identical in all 5 configs; seeds 1, 2 and 3 all pass |
| `correctness` (SmolLM2-135M shape, random weights) | (a), harder | **PASS** | 12/12 in all 5 configs, 30 layers. 56 s |
| `correctness` (real `HuggingFaceTB/SmolLM2-135M` weights) | (a), real model | **PASS** | 12/12 in all 5 configs. 5 min 20 s, mostly the download |
| `throughput` (SmolLM2-135M shape, 16 requests) | extra | **PASS** | 4.52x wall-clock (need ≥ 1.5x); outputs identical |

**Overall: S3 PASSES all three gate parts (a), (b), (c).**

### (a) Correctness, tiny random Llama, seed 1

```
block budget max_seqs blocks | steps preempt chunk_steps mixed | exact/12  min_gap_at_flip
   16   2048      128   1006 |    25       0           0     7 |  12/12  -
   16      8      128   1006 |    97       0          91    82 |  12/12  -
    4     32      128     26 |   143      41          60    46 |  12/12  -
   64     16        4      2 |   146       5          50    24 |  12/12  -
    1      5      128     97 |   230      16         206   113 |  12/12  -
correctness: PASS
```

Real SmolLM2-135M weights gave the same table shape: 12/12 everywhere, 6-22 preemptions in the
tight configs. No near-tie flips at all on CPU FP32, so the RK-17 fallback (explain a flip by
the top-1/top-2 gap) was never needed here.

### (b) Fake-runner gains (simulated step cost 5 ms + 0.02 ms/token, assumed)

```
run                                          steps gen_tok/s(sim)  sched_ms/step(real)
sequential, max_num_seqs=1                    2048          198.3               0.0016
continuous, max_num_seqs=32, budget=512         68         4783.1               0.0281
1 request, sequential config                    64          198.5               0.0015
1 request, continuous config                    64          198.5               0.0015
speedup = 24.12x (need >= 3x); 1-request slowdown = 0.00% (need <= 5%); outputs identical: True
```

The 24x comes from the assumed cost model (fixed cost dominates), not from this laptop. The
real scheduler time is added on top, so the figure moves a little between runs (24.12x to 24.17x
seen). It shows
the scheduler packs 32 decodes into one step; it does not predict GPU numbers.

### (c) Fuzzed invariants (first 10 of 40 trials)

```
trial bs budget max_seqs blocks steps preempt mismatches
   0 2 256 1 117 1065 0 0
   1 64 8 4 6 874 9 0
   2 16 256 4 24 506 13 0
   3 16 32 128 15 732 168 0
   ...
requests=2000 mismatches=0 preemptions=1346 chunked_prefill_steps=53970 mixed_steps=9325
fake: PASS
```

### Mutants

```
  block index off-by-one                 caught: yes (output mismatch)
  blocks leaked on finish                caught: yes (AssertionError: blocks leaked or double-freed)
  stale num_computed after preemption    caught: yes (output mismatch)
  double free                            caught: yes (AssertionError: blocks leaked or double-freed)
```

### Real CPU throughput (extra), SmolLM2-135M shape, random weights, FP32, 8 torch threads

```
sequential (max_num_seqs=1)                steps= 1024 wall=   56.3 s gen_tok/s=   18.2 sched_ms/step=0.015
continuous (max_num_seqs=32, budget=512)   steps=   66 wall=   12.5 s gen_tok/s=   82.2 sched_ms/step=0.041
HF batch-1 with HF KV cache (first 4 reqs, context only) gen_tok/s=   17.8
speedup continuous/sequential = 4.52x ; outputs identical across the two runs: True
```

Our sequential paged path (18.2 tok/s) is about as fast as HF's own batch-1 loop (17.8 tok/s),
so the 4.52x is a real batching gain, not a slow baseline. Python attention is a per-request
loop, so this number is a floor, not a forecast.

### Trace files

`python3 run_spike.py trace` wrote `spikes/s3-paged-scheduler/traces/s3_seed1.jsonl`: 5 traces,
953 lines, 146 KB (block sizes 1/4/16, budgets 8/32, up to 42 preemptions in one trace). The
format is in the [README](../../spikes/s3-paged-scheduler/README.md#trace-format). Each step row
carries `engine_step`, the loop clock that `arrival_step` uses. (Added in review: trace 1 has no
arrival at step 0, so the executed-step index alone was off by one against arrivals.)

### Review check (2026-11-27)

A second agent re-ran the checks and tried to break them.

| What | Result |
|---|---|
| Re-ran `fake`, `mutants`, `fake-speed`, `trace` | Same numbers as above; trace file byte-identical before the format fix |
| Re-ran `correctness`, tiny model, seeds 1, 2, 3 | 12/12 in all 5 configs, same tables |
| Re-ran `correctness` with real SmolLM2-135M weights (cached, offline) | 12/12 in all 5 configs; 6-22 preemptions in the tight configs, as above |
| Re-ran `throughput --requests 16` | 4.51x (was 4.52x). Absolute speed differs (sequential 22.3 tok/s, HF batch-1 22.0 tok/s, vs 18.2/17.8 before), so treat tok/s as laptop-load dependent; the ratio and the paged-vs-HF parity hold |
| Planted the block-index off-by-one bug into the **torch** path | `correctness` FAILs (8+ requests differ, most at output token 0). So check (a) can fail; it is not a rubber stamp |
| Tiny random model logit gaps | Top-1/top-2 gaps go down to ~2e-3. Exact match still held on CPU FP32, but on GPU FP16 near-ties will flip (RK-17 two-tier tests) |
| Fix: trace step clock | Step rows now carry `engine_step` (see Trace files) |
| Fix: `all --requests 16` | It used to run the (b) gate with 16 requests, not 32. `fake-speed` now always uses 32; `--requests` sizes only `throughput` |
| Weights size | Measured with `du`: 257 MiB in `~/.cache/huggingface` (was "about 270 MB" from memory) |

### Not yet run

| Item | Why |
|---|---|
| Owner review and explain-back of `engine.py` | Needs the owner (K1 measures this pace) |
| Kaggle cell | Not needed: everything ran on the laptop |

### Problems hit

| Problem | What we did |
|---|---|
| The first `uv pip install` of CPU torch timed out at 500 s (slow 176 MB download) | Re-ran it in the background with no time limit; it finished |
| `transformers` 4.57 warns that `torch_dtype` is deprecated | Switched to `dtype=` |
| The S3 driver ran in a git-ignored `.venv`; no Python is in the engine | As intended: Python is only the oracle |

## 9. Decision it feeds

| Decision | Effect of this spike |
|---|---|
| [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md) paged KV | Supported. Block tables + free list + all-or-nothing allocation give exact output under preemption and block sizes 1-64. Block size stays a config value; ADR's default (16) is fine |
| [ADR-0017](../adr/0017-token-budget-step-scheduler.md) token-budget scheduler | Supported. One token budget, running-first, chunked prefill and FCFS recompute preemption are correct and give batching gains. No design change needed |
| FR-S11 scheduler-to-KV interface | The narrow interface held: the scheduler only calls `allocate_slots`, `free_request`, `num_free`; the runner only calls `slots` |
| FR-S13 fake runner + trace replay | The fake runner and `traces/s3_seed1.jsonl` are the seed of the C++ trace-replay suite. The Python engine stays as the oracle; the code is not ported |
| M3 start (E3.1, E3.2) | Gate open for E3.1/E3.2 once the owner has reviewed the code. Copy-on-write sharing for parallel sampling is still untested (ref counts are always 1 here) |

### What this spike does not cover

| Gap | Where it is handled |
|---|---|
| Prefix cache, copy-on-write sharing (ref counts are always 1 here), parallel sampling | ADR-0016; M3/M4 tickets. Trace replay must add cache-on vs cache-off equality |
| Cancel during a step | C++ engine thread design (RK-01 mitigation) |
| C++ memory bugs (use-after-free, double free in raw arrays, int32 overflow) | Block manager under ASan/UBSan + fuzzed trace replay at M3 start |
| Host cost per step in C++ (RK-21) | M3/M4 profiling; Python timings here are not evidence for it |
| GPU numerics (FP16, non-deterministic reductions) | RK-17 two-tier tests on the T4 |
