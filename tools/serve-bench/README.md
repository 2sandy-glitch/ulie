# tools/serve-bench/

**Owner:** Santhosh · **Status:** in use · **Last updated:** 2026-12-26

Measures any OpenAI-compatible server the same way, so ULIE can be compared with other engines on
one machine. Standard library only; never used by the engine at run time.

| Script | What it does |
|---|---|
| `compare_serving.py` | 1 warm-up, then N single-user runs (median tokens/s and first-token time), then M users at once (total tokens/s, per-user tokens/s, first-token p50); `--json` writes the numbers |
| `serve_matrix.py` | A grid of prompt sizes x user counts. Every request gets its own prompt with a unique opening line, so no request can reuse another's cached prefix. Each cell is repeated; it reports median, p99 and a 95% bootstrap interval of the median for first-token time, per-user and total tokens/s, plus the server's own token counts and GPU samples (`nvidia-smi`). `--json` writes the numbers after every cell |
| `overload.py` | More clients than the server can hold, back to back (T40): passes when every answer is a full 200 or a 503 with `Retry-After`, the 503s equal `ulie_request_rejected_total`, and the server still answers afterwards |
| `feature_matrix.py` | Feature on/off check for a version gate (T69): starts `ulie serve` with the defaults, then once with each v0.2 feature switched, and compares greedy answers one by one, all at once, and with the defaults; also checks `n` > 1 and logprobs. GPU features are added with `--device cuda:0` |

```bash
python3 tools/serve-bench/compare_serving.py --url http://127.0.0.1:8100 --name ulie-fp32 \
    --max-tokens 256 --runs 3 --users 8 --json out.json
```

```bash
python3 tools/serve-bench/serve_matrix.py --url http://127.0.0.1:8190 --name ulie-fp32 \
    --sizes 40,1000,3700 --users 1,8 --repeats 3 --max-tokens 256 --json ulie-fp32.json
```

Prefer `serve_matrix.py` for new comparisons: `compare_serving.py` sends one fixed prompt, so an engine
with prefix caching on serves most of it from cache.

Run one server at a time on the GPU, with the same model, KV size and `--max-tokens`. Save the
results under `results/comparisons/<date>-<machine label>-<engine>/` and list them in
[results/README.md](../../results/README.md).
