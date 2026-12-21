# ULIE vs vLLM on one RTX A4000, many prompts (2026-12-21)

**Owner:** Santhosh · **Machine:** `pc-1` · **ULIE:** `a3e8c0b` (dev/dec-2026) · **Numbers:** [results.json](results.json)

The second side-by-side measurement with vLLM. It replaces
[2026-12-14-pc-1-vllm](../2026-12-14-pc-1-vllm/README.md), which used one fixed prompt for every request.
Here every request has its own prompt, there are three prompt sizes, prefix caching is off on both
engines, and every number has a 95% interval. Both servers were driven by the same client,
[tools/serve-bench/serve_matrix.py](../../../tools/serve-bench/serve_matrix.py), one server at a time on the GPU.

## Setup

| Item | Value |
|---|---|
| GPU | NVIDIA RTX A4000 16 GB, Ampere sm_86, driver 621.47, Ubuntu 24.04 on WSL2 |
| CPU, RAM | AMD Ryzen 9 7900X (12 cores), 23 GB visible to WSL2 |
| Model | Qwen/Qwen2.5-3B-Instruct, safetensors from the Hugging Face cache |
| Request | streaming chat completion, `max_tokens` 256, temperature 0; every request returned 256 tokens |
| Grid | prompt sizes ~103, ~979 and ~3,421 real tokens (client targets 40, 1000 and 3700; the chat template adds tokens) x 1 and 8 users at once |
| Repeats | 3 per cell per run, 2 runs per engine config (r1 and r2), so 6 repeats: 6 requests per 1-user cell, 48 per 8-user cell |
| KV cache | 1 GiB on both engines, `max-model-len` 4096 |
| ULIE | `a3e8c0b`, CUDA preset, Release, `CMAKE_CUDA_ARCHITECTURES=86-real`; GEMM through cuBLAS (checked in every ULIE server log: `"gemm":"cublas"`) |
| vLLM | 0.35.0 in its own venv |
| Order | r1-ulie-fp32, r1-vllm-fp32, r1-vllm-bf16, then r2 in reverse (r2-vllm-bf16, r2-vllm-fp32, r2-ulie-fp32), then pc-ulie-fp32 and pc-vllm-fp32 with prefix caching on |
| Background | other GPU work on the machine was stopped for the run; the card idled at about 0.85 GB and 1% before and after |

Server commands (`<dir>` is the model snapshot folder):

```bash
# ULIE, prefix cache off (pc run: --prefix-caching on)
ulie serve --model <dir> --kv-cache-mib 1024 --max-model-len 4096 --prefix-caching off --port 8190

# vLLM, --dtype float32 or bfloat16 (pc run: no --no-enable-prefix-caching)
vllm serve <dir> --served-model-name Qwen/Qwen2.5-3B-Instruct --dtype float32 --host 127.0.0.1 --port 8191 \
    --max-model-len 4096 --gpu-memory-utilization 0.92 --max-num-seqs 8 --max-num-batched-tokens 2048 \
    --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8]}' --disable-extensible-kv-cache \
    --kv-cache-memory-bytes 1073741824 --no-enable-prefix-caching
```

Client command, once per server run:

```bash
python3 tools/serve-bench/serve_matrix.py --url http://127.0.0.1:<port> --name <run> --tag <run> \
    --repeats 3 --json <run>.json     # defaults: --sizes 40,1000,3700 --users 1,8 --max-tokens 256 --seed 0
```

**Prompts.** Each request gets its own prompt: an opening line with a unique tag, then random
sentences made from a fixed word list (filler to reach the size), then the same closing instruction.
The shortest one looks like this:

> Request r1-ulie-fp32-40-1-0-0-0.844421851525. Ladder island lantern signal weather bridge festival
> machine. Using the notes above as loose inspiration, write a detailed, long story about a robot who
> learns to paint in a small village. Describe every day.

Requests share only the chat template's fixed head, so a prefix cache has almost nothing to reuse. In
the prefix-cache-on runs vLLM logged a hit rate of 0.0% throughout.

**Statistics.** First-token time and per-user tokens/s are per request; total tokens/s is per repeat
(all tokens of all users / wall time). For each engine config the r1 and r2 runs are pooled (6 repeats)
and the median, p99 and a 95% bootstrap interval of the median are recomputed with the client's own
functions. The tables show the median and the interval in brackets.

## Results (prefix cache off, r1 + r2 pooled)

### Time to first token, ms: median (95% interval) / p99

| Prompt | Users | ULIE FP32 | vLLM FP32 | vLLM BF16 |
|---|---|---|---|---|
| ~103 tok | 1 | 136 (124-149) / 158 | 145 (138-152) / 152 | 39 (35-57) / 58 |
| ~103 tok | 8 | 921 (915-935) / 1,019 | 964 (882-976) / 1,000 | 180 (177-182) / 189 |
| ~979 tok | 1 | 1,624 (1,424-1,702) / 1,704 | 1,068 (1,040-1,143) / 1,155 | 192 (187-198) / 201 |
| ~979 tok | 8 | 6,607 (5,283-8,823) / 11,384 | 5,579 (3,361-7,613) / 8,735 | 930 (573-1,286) / 1,470 |
| ~3,421 tok | 1 | 8,396 (7,781-8,543) / 8,632 | 3,750 (3,713-4,006) / 4,011 | 635 (633-657) / 668 |
| ~3,421 tok | 8 | 64,451 (42,128-72,410) / 121,534 | 24,737 (13,912-39,000) / 50,034 | 3,144 (2,362-3,966) / 5,520 |

### Tokens/s each user sees: median (95% interval)

| Prompt | Users | ULIE FP32 | vLLM FP32 | vLLM BF16 |
|---|---|---|---|---|
| ~103 tok | 1 | 20.0 (19.5-20.3) | 25.9 (25.7-26.0) | 45.2 (44.7-45.5) |
| ~103 tok | 8 | 15.2 (15.1-15.2) | 17.8 (17.6-17.8) | 40.9 (40.9-41.5) |
| ~979 tok | 1 | 15.5 (15.4-15.8) | 25.4 (25.1-25.5) | 43.5 (42.9-43.7) |
| ~979 tok | 8 | 10.4 (9.7-11.1) | 14.7 (13.3-16.5) | 35.7 (34.7-37.1) |
| ~3,421 tok | 1 | 9.7 (9.5-9.7) | 24.3 (24.3-24.4) | 42.8 (42.4-43.1) |
| ~3,421 tok | 8 | 5.8 (5.8-5.9) | 12.8 (12.1-12.9) | 25.2 (24.0-26.2) |

### Total tokens/s, all users: median (95% interval)

| Prompt | Users | ULIE FP32 | vLLM FP32 | vLLM BF16 |
|---|---|---|---|---|
| ~103 tok | 1 | 19.9 (19.3-20.2) | 25.6 (25.4-25.8) | 45.0 (44.5-45.4) |
| ~103 tok | 8 | 115.4 (114.0-116.7) | 133.8 (131.7-140.0) | 321.6 (314.9-325.8) |
| ~979 tok | 1 | 14.2 (14.1-14.6) | 23.0 (22.6-23.1) | 42.3 (41.7-42.4) |
| ~979 tok | 8 | 65.5 (63.5-66.3) | 88.7 (87.8-90.0) | 252.2 (249.5-252.7) |
| ~3,421 tok | 1 | 7.4 (7.3-7.5) | 18.0 (17.7-18.1) | 38.9 (38.4-39.0) |
| ~3,421 tok | 8 | 13.8 (13.7-13.8) | 30.2 (29.9-30.4) | 133.8 (132.2-134.9) |

No request failed in any run; every server started. No cell was re-run.

## What this shows

- **Short prompt, first token: a tie.** At ~103 tokens ULIE and vLLM FP32 overlap: 136 vs 145 ms for
  one user, 921 vs 964 ms for 8 users. The 2026-12-14 run showed ULIE far ahead under load (157 vs
  524 ms); that lead does not hold once every request has its own prompt.
- **Long prompts, first token: ULIE loses.** At ~979 tokens ULIE needs 1,624 ms vs 1,068 ms; at ~3,421
  tokens 8,396 ms vs 3,750 ms for one user, and 64,451 ms vs 24,737 ms median with 8 users (ULIE p99
  121,534 ms). ULIE's prefill is the clearest gap.
- **Decode at the same precision: vLLM is faster, and the gap grows with context.** One user sees
  20.0 vs 25.9 tok/s at ~103 tokens, 15.5 vs 25.4 at ~979 and 9.7 vs 24.3 at ~3,421. vLLM's decode
  speed barely changes with context length; ULIE's halves, which suggests ULIE's attention over a
  long KV cache.
- **8 users, total throughput:** ULIE 115.4 vs 133.8 tok/s at ~103 tokens, 65.5 vs 88.7 at ~979 and
  13.8 vs 30.2 at ~3,421.
- **BF16:** vLLM BF16 gives 1.7-2.4x the per-user decode speed of vLLM FP32 and a much faster first token. ULIE has FP32
  compute only, so this column is for reference.
- **Progress since 2026-12-14:** one-user decode on a short prompt went from 13.2 tok/s (ULIE 0.1.0,
  old client) to 20.0 tok/s now, while vLLM FP32 stayed at about the same speed (25.2 then, 25.9 now).

## What to fix next

Each gap above, its likely cause and the issue that tracks the fix. The causes are inferences from
these numbers, not yet profiled.

| Gap | Likely cause | Fix |
|---|---|---|
| One-user decode halves from 20.0 to 9.7 tok/s as context grows to ~3,421 tokens; vLLM stays at 24.3 | Decode attention over a long KV cache. At ~3,421 tokens a step reads about 252 MB of FP32 KV (36 layers x 2 x 2 KV heads x 128 x 4 bytes per token) next to 12.3 GB of weights, about 2% more bytes, yet the step takes twice as long. So the kernel is short of parallel work per head, not short of bandwidth | Split-KV decode attention [#65](https://github.com/2sandy-glitch/ulie/issues/65) |
| First token on long prompts: 8,396 vs 3,750 ms at ~3,421 tokens (about 410 vs 910 prompt tokens/s) | Prefill attention. Both engines run the projections through cuBLAS, so the difference is the simple tiled prefill kernel (T24) | FlashAttention-style paged prefill (T54) |
| Short-context decode: 20.0 vs 25.9 tok/s | Per-step overhead: one launch per kernel, sampling on the host, step inputs built on the host | Decode graphs (ST1, [#60](https://github.com/2sandy-glitch/ulie/issues/60)), GPU sampling ([#43](https://github.com/2sandy-glitch/ulie/issues/43)), GPU input building ([#61](https://github.com/2sandy-glitch/ulie/issues/61)), [#130](https://github.com/2sandy-glitch/ulie/issues/130) |
| vLLM BF16 vs FP32: 1.7-2.4x decode, much faster prefill | Half the bytes per token, and tensor cores | 16-bit weights [#59](https://github.com/2sandy-glitch/ulie/issues/59) |
| A missing vendor BLAS library made first token ~6x slower and was logged only at info level | Silent fallback to the generic GEMM | [#165](https://github.com/2sandy-glitch/ulie/issues/165) |

## Round to round

Median first token ms / per-user tok/s / total tok/s for each round. r1 ran ULIE first and r2 ran it
last, so drift over the evening would show up as an r1-r2 difference in opposite directions.

| Engine | Prompt | Users | r1 | r2 |
|---|---|---|---|---|
| ULIE FP32 | ~103 | 1 | 140 / 20.1 / 19.9 | 133 / 19.6 / 19.4 |
| ULIE FP32 | ~103 | 8 | 934 / 15.3 / 116.4 | 920 / 15.1 / 114.6 |
| ULIE FP32 | ~979 | 1 | 1,579 / 15.8 / 14.5 | 1,669 / 15.5 / 14.1 |
| ULIE FP32 | ~979 | 8 | 6,641 / 10.6 / 66.1 | 6,607 / 10.4 / 65.3 |
| ULIE FP32 | ~3,421 | 1 | 8,416 / 9.7 / 7.4 | 8,376 / 9.6 / 7.3 |
| ULIE FP32 | ~3,421 | 8 | 64,375 / 5.8 / 13.8 | 64,694 / 5.8 / 13.7 |
| vLLM FP32 | ~103 | 1 | 140 / 25.9 / 25.7 | 151 / 25.9 / 25.6 |
| vLLM FP32 | ~103 | 8 | 964 / 17.8 / 134.0 | 993 / 17.8 / 133.5 |
| vLLM FP32 | ~979 | 1 | 1,084 / 25.4 / 23.1 | 1,053 / 25.3 / 23.0 |
| vLLM FP32 | ~979 | 8 | 5,591 / 14.7 / 88.8 | 5,567 / 14.6 / 88.6 |
| vLLM FP32 | ~3,421 | 1 | 3,765 / 24.3 / 17.9 | 3,735 / 24.3 / 18.0 |
| vLLM FP32 | ~3,421 | 8 | 24,728 / 12.8 / 30.4 | 24,737 / 12.7 / 30.2 |
| vLLM BF16 | ~103 | 1 | 36 / 45.4 / 45.3 | 56 / 45.1 / 44.9 |
| vLLM BF16 | ~103 | 8 | 180 / 41.5 / 324.1 | 183 / 40.9 / 319.1 |
| vLLM BF16 | ~979 | 1 | 193 / 43.4 / 42.2 | 191 / 43.6 / 42.4 |
| vLLM BF16 | ~979 | 8 | 943 / 35.4 / 250.0 | 919 / 35.7 / 252.3 |
| vLLM BF16 | ~3,421 | 1 | 636 / 43.0 / 39.0 | 634 / 42.8 / 38.8 |
| vLLM BF16 | ~3,421 | 8 | 3,144 / 25.2 / 132.3 | 3,120 / 25.3 / 134.7 |

Throughput moved by at most a few percent between rounds for every engine. First-token medians agree
within about 8% except vLLM BF16 at ~103 tokens and one user (36 vs 56 ms), a cell where a few ms of
noise is a large share.

## Prefix cache on vs off

Same client, FP32, one run with prefix caching on (pc) against the pooled r1 + r2 runs with it off.
First-token medians in ms, total tokens/s.

| Engine | Prompt | Users | TTFT off | TTFT on | total tok/s off | total tok/s on |
|---|---|---|---|---|---|---|
| ULIE FP32 | ~103 | 1 | 136 | 127 | 19.9 | 19.8 |
| ULIE FP32 | ~103 | 8 | 921 | 720 | 115.4 | 115.4 |
| ULIE FP32 | ~979 | 1 | 1,624 | 1,571 | 14.2 | 14.2 |
| ULIE FP32 | ~979 | 8 | 6,607 | 6,612 | 65.5 | 65.7 |
| ULIE FP32 | ~3,421 | 1 | 8,396 | 8,111 | 7.4 | 7.3 |
| ULIE FP32 | ~3,421 | 8 | 64,451 | 64,925 | 13.8 | 13.8 |
| vLLM FP32 | ~103 | 1 | 145 | 148 | 25.6 | 25.6 |
| vLLM FP32 | ~103 | 8 | 964 | 984 | 133.8 | 134.0 |
| vLLM FP32 | ~979 | 1 | 1,068 | 1,039 | 23.0 | 22.8 |
| vLLM FP32 | ~979 | 8 | 5,579 | 5,621 | 88.7 | 87.9 |
| vLLM FP32 | ~3,421 | 1 | 3,750 | 3,748 | 18.0 | 18.1 |
| vLLM FP32 | ~3,421 | 8 | 24,737 | 23,110 | 30.2 | 33.9 |

With unique prompts the cache has nothing to reuse (vLLM logged a 0.0% hit rate; ULIE reported 0
cached tokens; vLLM does not report cached tokens in the stream), so this checks that turning the
cache on costs nothing. It does not. The one larger difference, ULIE ~103 tokens x 8 users (921 ms off,
720 ms on), comes from a single pc run and its cause is not confirmed: it may be noise, conditions, or
the shared chat-template head. This run says nothing about workloads that do share prefixes.

## Conditions

`conditions.log` records temperature, utilisation, memory and SM clock before each server, when it is
ready, and after the client; the client also samples `nvidia-smi` once a second during each cell.

| Run | Before: temp C / SM MHz | After: temp C / util % / SM MHz | During cells: temp C (cell medians) | During: SM MHz cell medians | During: SM MHz lowest sample | Memory MiB |
|---|---|---|---|---|---|---|
| r1-ulie-fp32 | 73.8 / 210 | 94.4 / 99 / 1,785 | 90.4-95.1 | 1,065-1,642 | 660 | 14,270 |
| r1-vllm-fp32 | 81.2 / 210 | 93.3 / 100 / 1,215 | 88.5-94.5 | 855-1,575 | 675 | 14,228 |
| r1-vllm-bf16 | 80.8 / 210 | 93.8 / 80 / 1,200 | 85.4-94.0 | 1,005-1,515 | 840 | 8,422 |
| r2-vllm-bf16 | 82.5 / 210 | 93.8 / 92 / 1,065 | 86.6-94.0 | 1,005-1,500 | 840 | 8,422 |
| r2-vllm-fp32 | 82.4 / 210 | 93.1 / 57 / 1,350 | 89.6-94.6 | 825-1,560 | 735 | 14,228 |
| r2-ulie-fp32 | 81.3 / 210 | 94.5 / 94 / 1,755 | 90.9-95.2 | 1,095-1,635 | 765 | 14,256 |
| pc-ulie-fp32 | 81.1 / 210 | 94.4 / 70 / 1,590 | 91.8-95.3 | 1,095-1,635 | 675 | 14,256 |
| pc-vllm-fp32 | 80.9 / 210 | 93.2 / 100 / 1,575 | 88.7-94.5 | 855-1,575 | 690 | 14,279 |

- **The card ran hot and throttled during every run.** It reached 85-95 C within each run, and the SM
  clock dropped from about 1,900 MHz (seen at ready for ULIE) to medians of 825-1,640 MHz, with single
  samples as low as 660 MHz. Absolute numbers are therefore lower than a cool card would give, most of
  all for prefill, which is compute bound; decode is memory bound and less affected.
- **It hit both engines about evenly.** Temperature and clock ranges are similar for ULIE and vLLM
  FP32 runs, and the alternating order (ULIE first in r1, last in r2) shows no drift: r1 and r2
  medians agree to within a few percent for both engines. The ranking would not change.
- A few `nvidia-smi` samples in the ULIE runs read 0 C or over 500 C; these are read errors under WSL2
  and are left out of the ranges above (cell medians are not affected).

## What went wrong before this run

1. **ULIE without cuBLAS.** The first ULIE launch was started without the toolchain environment, so the
   cuBLAS library did not load and ULIE fell back to its generic GPU GEMM. It logged that only at info
   level. First token was about 6x slower (~979-token prompt: 7.1 s, against 1.1 s with cuBLAS in a
   check run). Those numbers were discarded. The run script now loads the toolchain environment, and
   every ULIE server log of this run shows `"gemm":"cublas"`.
2. **Wall clock jumped.** The first attempt timed requests with `time.time()`. The WSL2 clock jumped and
   one first-token time came out at -723 ms. That attempt was stopped and discarded. The client now
   uses `time.monotonic()`.

## Compared with 2026-12-14

| | 12-14 ULIE 0.1.0 | 12-21 ULIE `a3e8c0b` | 12-14 vLLM FP32 | 12-21 vLLM FP32 |
|---|---|---|---|---|
| 1 user: tokens/s | 13.2 | 20.0 | 25.2 | 25.9 |
| 1 user: first token | 68 ms | 136 ms | 87 ms | 145 ms |
| 8 users: total tokens/s | 79.8 | 115.4 | 126.5 | 133.8 |
| 8 users: first token p50 | 157 ms | 921 ms | 524 ms | 964 ms |

12-21 figures are the ~103-token cells. Why they differ:

- The 12-14 client sent the same ~40-token prompt for every request, with prefix caching on in ULIE by
  default (and most likely in vLLM). Repeated requests could reuse the cached prompt, which made first
  token look fast, ULIE's most of all. Here every prompt is new and about 2.5x longer.
- ULIE's serve path got faster between 0.1.0 and `a3e8c0b`: one-user decode is up from 13.2 to 20.0 tok/s.
- 12-14 ran with other GPU work on the machine; this run did not. Both days the card was hot.
- It is not known whether ULIE had cuBLAS loaded on 12-14: the only launch script left from that day
  loads the toolchain environment (so cuBLAS was probably found) but ran with `--log-level warn`, so the
  GEMM choice was never logged.

## Limits

- Synthetic filler prompts: random words, not real conversations. Output length is fixed at 256 tokens.
- One machine, one GPU, WSL2, a hot card that throttled. Other GPUs and bare Linux may rank differently.
- 6 repeats per cell (3 per round); 8-user cells have wide first-token intervals.
- One model (Qwen2.5-3B-Instruct) and FP32 only for ULIE.
- Prefix cache on was measured once per engine, with prompts that share almost nothing.

## Reproduce

```bash
# one server at a time (commands above), then:
python3 tools/serve-bench/serve_matrix.py --url http://127.0.0.1:8190 --name r1-ulie-fp32 --tag r1-ulie-fp32 \
    --repeats 3 --json r1-ulie-fp32.json
```

Pool the runs and recompute the statistics with `serve_matrix.stats`; [results.json](results.json)
keeps the summary (per-request lists are not committed).
