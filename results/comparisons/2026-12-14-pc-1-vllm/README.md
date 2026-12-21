# ULIE vs vLLM on one RTX A4000 (2026-12-14)

> **Superseded** by [2026-12-21-pc-1-vllm-v2](../2026-12-21-pc-1-vllm-v2/README.md). Kept as a record;
> the numbers below are unchanged. Do not quote them. Its weak points:
>
> - One fixed ~40-token prompt for every user and every run. ULIE had prefix caching on by default,
>   and vLLM most likely did too, so repeated requests could reuse a cached prompt. That flatters
>   first-token times, ULIE's most of all.
> - 3 runs per number, medians only, no intervals.
> - The GPU was shared with other work on the machine (about 40% busy) and ran hot.
> - It is not known whether ULIE had cuBLAS loaded. When cuBLAS does not load, ULIE falls back to a
>   much slower generic GPU GEMM and says so only at info level. The only launch script left from
>   that day sources the toolchain environment (so cuBLAS was probably found), but it ran with
>   `--log-level warn`, so the GEMM choice was never logged, and that log was overwritten later.

**Owner:** Santhosh · **Machine:** `pc-1` · **ULIE:** 0.1.0 (`f29a402`) · **Numbers:** [results.json](results.json)

The first side-by-side measurement with another serving engine. Both servers were driven by the same
client, [tools/serve-bench/compare_serving.py](../../../tools/serve-bench/compare_serving.py), one at a time on the GPU.

## Setup

| Item | Value |
|---|---|
| GPU | NVIDIA RTX A4000 16 GB, Ampere sm_86, Ubuntu 24.04 on WSL2 |
| Model | Qwen/Qwen2.5-3B-Instruct, safetensors from the Hugging Face cache |
| Request | one fixed story prompt, `max_tokens` 256, temperature 0, streaming chat completions |
| Runs | 1 warm-up, then 3 single-user runs (median), then 8 users at once |
| KV cache | 1 GiB on both engines |
| ULIE | `ulie serve --model <dir> --kv-cache-mib 1024 --max-model-len 4096` |
| vLLM | 0.35.0, torch 2.14.0, CUDA 13.0: `vllm serve <dir> --dtype <float32 or bfloat16> --max-model-len 4096 --gpu-memory-utilization 0.92 --max-num-seqs 8 --max-num-batched-tokens 2048 --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8]}' --disable-extensible-kv-cache --kv-cache-memory-bytes 1073741824` |

vLLM's default extensible KV cache failed to start on WSL2 (no memory left after warm-up), so it ran
with a fixed 1 GiB cache, the same size as ULIE's. CUDA graphs stayed on.

## Results

| | ULIE 0.1.0 FP32 | vLLM FP32 | vLLM BF16 |
|---|---|---|---|
| 1 user: tokens/s | 13.2 | 25.2 | 43.2 |
| 1 user: first token | **68 ms** | 87 ms | 34 ms |
| 8 users: total tokens/s | 79.8 | 126.5 | 297.3 |
| 8 users: tokens/s each user sees | 10.0 | 16.3 | 37.6 |
| 8 users: first token p50 | **157 ms** | 524 ms | 112 ms |

- At the same precision vLLM is 1.9x faster for one user and 1.6x faster for 8 users. It runs close to
  the FP32 memory roofline (12.4 GB of weights read per token at about 300 GB/s is about 25 tok/s);
  ULIE reaches about half. Tracked in [#130](https://github.com/2sandy-glitch/ulie/issues/130).
- The gap is mostly in the serve path, not the kernels: measured back to back later the same day,
  `ulie bench` decode-b1 on this model gave 19.7 tok/s (76% of the roofline), while `ulie serve`
  gave 10.1 tok/s streaming and 9.9-12.7 tok/s without streaming. See the re-check below.
- ULIE gives the first token sooner than vLLM FP32, most clearly under load (157 ms vs 524 ms).
- BF16 halves the bytes per token; ULIE 0.1.0 has FP32 compute only.

An interactive chat check on the same ULIE server (400 tokens, temperature 0.7) gave 9.5 tok/s cold and
13.3 tok/s warm.

## Conditions and the later re-check

The GPU is shared with another service on the same machine that keeps it about 40% busy and holds
about 1.7 GB, so all numbers here carry that background load. Later the same day, with the card at
95-96 C:

- `ulie bench` on Qwen3-0.6B passed but ran about 30% below the [v0.1.0 results](../../v0.1.0/README.md):
  decode-b1 54.4 tok/s (release 77.6), add 201.9 GB/s (release 283.8), serve-8 253.1 tok/s (release 409.6).
- `ulie serve` with the 3B model stalled (2 tokens in 400 s) and did not release requests from a
  closed client: [#131](https://github.com/2sandy-glitch/ulie/issues/131).

- After the card cooled to 77 C (background load about 10%), back to back on Qwen2.5-3B:
  `ulie bench` decode-b1 19.7 tok/s (76.5% of roofline), prefill-512 580 tok/s, serve-8 90.2 tok/s;
  then `ulie serve` 1 user 10.1 tok/s (first token 85 ms), 8 users 75.6 tok/s total; non-streaming
  requests 9.9-12.7 tok/s. The serve stall did not happen again.

Compare numbers only between runs made under the same conditions.

## Reproduce

```bash
# start one server at a time, then:
python3 tools/serve-bench/compare_serving.py --url http://127.0.0.1:8100 --name ulie-fp32 --json ulie-fp32.json
python3 tools/serve-bench/compare_serving.py --url http://127.0.0.1:8101 --name vllm-fp32 --json vllm-fp32.json
```
