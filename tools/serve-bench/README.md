# tools/serve-bench/

**Owner:** Santhosh · **Status:** in use · **Last updated:** 2026-12-14

Measures any OpenAI-compatible server the same way, so ULIE can be compared with other engines on
one machine. Standard library only; never used by the engine at run time.

| Script | What it does |
|---|---|
| `compare_serving.py` | 1 warm-up, then N single-user runs (median tokens/s and first-token time), then M users at once (total tokens/s, per-user tokens/s, first-token p50); `--json` writes the numbers |

```bash
python3 tools/serve-bench/compare_serving.py --url http://127.0.0.1:8100 --name ulie-fp32 \
    --max-tokens 256 --runs 3 --users 8 --json out.json
```

Run one server at a time on the GPU, with the same model, KV size and `--max-tokens`. Save the
results under `results/comparisons/<date>-<machine label>-<engine>/` and list them in
[results/README.md](../../results/README.md).
