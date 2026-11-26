# Spike S3: paged KV block manager + token-budget scheduler (CPU)

Throwaway Python code. It answers one question: do a paged KV block manager and a
token-budget scheduler keep greedy output identical to Hugging Face `transformers`, and do
they give real batching gains? The full write-up, pass/fail rules and results are in
[docs/spikes/s3-paged-scheduler.md](../../docs/spikes/s3-paged-scheduler.md).

The real engine writes this in C++. This code is **not ported**. It stays as a reference
oracle and a trace generator for the C++ trace-replay suite (FR-S13).

## Files

| File | What it is |
|---|---|
| `engine.py` | `Request`, `BlockManager` (fixed pool, block tables, ref counts, free list, invariant check) and `Scheduler` (one token budget per step, running first, chunked prefill, FCFS recompute preemption). No tensors |
| `fake_runner.py` | A runner that writes token ids into a flat slot pool through the block table and "samples" a hash of what it reads back. A wrong block table gives a wrong token. `TimedFakeRunner` adds a simulated step cost |
| `paged_llama.py` | A Llama-layout forward pass that borrows HF weights and keeps K/V in a paged pool (NaN-filled, so a read of an unwritten slot poisons the output). `hf_greedy` is the HF reference |
| `run_spike.py` | The driver. Each check prints `PASS` or `FAIL`; exit code 0 only if all pass |
| `traces/s3_seed1.jsonl` | 5 fuzzed traces (config, requests, per-step plans, outputs) from `run_spike.py trace`. Format below |

## Checks

| Command | Plan gate part | Needs |
|---|---|---|
| `python3 run_spike.py fake` | (c) invariants after every step, fuzzed; outputs vs reference | Python 3.10+ only |
| `python3 run_spike.py mutants` | Shows the fake check catches 4 planted bugs | Python only |
| `python3 run_spike.py fake-speed` | (b) 32 requests ≥ 3x one-at-a-time; 1 request ≤ 5% slower | Python only |
| `python3 run_spike.py correctness` | (a) token-identical to HF greedy, tiny random Llama | torch (CPU), transformers |
| `python3 run_spike.py throughput` | Extra: real CPU wall-clock gain, SmolLM2-135M shape, random weights | torch, transformers |
| `python3 run_spike.py trace` | Not a check: writes `traces/s3_seed1.jsonl` | Python only |

Options: `--seed N`, `--requests N` (throughput only; `fake-speed` always uses the gate's 32),
`--hf-model HuggingFaceTB/SmolLM2-135M` (downloads real weights, ~257 MiB), `--shape
tiny|smollm2-135m-shape`, `--out FILE` (trace), `--json out.json`.

## Trace format

One JSON object per line. Each trace is a block of rows with the same `trace` number.

| `kind` | Fields | Meaning |
|---|---|---|
| `config` | `max_num_batched_tokens`, `max_num_seqs`, `num_blocks`, `block_size`, `fake_vocab` | Scheduler config for this trace |
| `request` | `rid`, `prompt`, `max_new_tokens`, `arrival_step` | Request added at the start of engine step `arrival_step` |
| `step` | `step`, `engine_step`, `items`, `preempted` | One executed step. `step` counts executed steps; `engine_step` is the loop clock arrivals use (idle steps are skipped). `items` = `[rid, num_computed_before, num_tokens]`; `preempted` = rids preempted while planning it |
| `result` | `rid`, `output`, `preemptions` | Final output tokens |

Outputs come from the fake runner: next token = `zlib.crc32(",".join(prefix ids)) % fake_vocab`,
where the prefix is read back through the block table. A replayer needs that rule to compare
outputs.

## Setup (laptop, CPU only)

```bash
cd spikes/s3-paged-scheduler
python3 run_spike.py fake && python3 run_spike.py mutants && python3 run_spike.py fake-speed

# torch checks: CPU wheels in a local venv (git-ignored)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match "torch==2.9.1" "transformers==4.57.3"
.venv/bin/python run_spike.py correctness
.venv/bin/python run_spike.py throughput --requests 16
```

No GPU is needed for any check.

## Known limits

- One thread, Python. Scheduler time per step is real but says little about C++ host cost.
- No prefix cache, no copy-on-write sharing (ref counts are always 1 here), no cancel.
- Python cannot show RK-01's memory bugs (use-after-free, int32 overflow). That is the job of
  the C++ block manager under ASan/UBSan at the start of M3.
