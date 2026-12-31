# Running ULIE

**Owner:** Santhosh · **Status:** in progress (`ulie generate` built in T11, `ulie serve` in T17) · **Last updated:** 2026-12-30 · **Applies to:** v0.1.0 (December 2026)

> **Planned for v0.1.0.** Command names and behaviour below are the design. Flags may change until
> the code lands; [configuration](configuration.md) is the source of truth for keys.

## 1. Commands

| Command | What it does | Loads a model |
|---|---|---|
| `ulie serve` | Starts the HTTP server ([API](api.md)); built in T17, continuous batching since T15 (CPU, FP32) | Yes |
| `ulie generate` | Generates text for one prompt, then exits (built in T11: CPU, FP32, greedy; sampling and stop strings since T16; a file of prompts is planned). Used for correctness checks | Yes |
| `ulie doctor` | Reports OS, CPU, GPUs, capabilities and chosen kernels | No |
| `ulie selftest` | Runs built-in correctness checks against locked golden outputs | Small built-in model or the given one |
| `ulie bench` | Runs the standard micro-benchmarks and writes a results JSON | Yes |
| `ulie --version` | Prints version, git commit, backends compiled in and their targets | No |

`doctor`, `selftest` and `bench` form the portable test kit: see
[developer-guide/test-kit.md](../developer-guide/test-kit.md).

## 1a. `ulie generate` (built, T11)

Generation for one prompt on the CPU in FP32, then exit. The reference path: one sequence,
a paged KV cache (T14; `--kv-cache contiguous` runs the T11 reference cache, same tokens).
Greedy arg-max by default; `--temperature` above 0 turns on sampling (T16) with top-k, top-p,
min-p and a seed.

```sh
ulie generate --model ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/<sha> \
    --prompt "The capital of France is" --max-new-tokens 16
ulie generate --model DIR --chat --prompt "Why is the sky blue?" --max-new-tokens 64
ulie generate --model DIR --prompt "Once upon a time" --temperature 0.8 --top-p 0.95 --seed 42
ulie generate --model DIR --prompt "List three colours:" --stop $'\n\n' --stop "4."
```

| Flag | Meaning | Default |
|---|---|---|
| `--model PATH` | Model folder with `config.json`, `*.safetensors`, `tokenizer.json` (the `model` config key, also `ULIE_MODEL`), or a [GGUF file](#1c-run-a-gguf-file-cpu-rfc-0009) | required |
| `--tokenizer DIR` | Only with a GGUF file: the folder with its Hugging Face text files | the folder of the file |
| `--prompt TEXT` | Prompt text. Without `--chat` it is encoded with the tokenizer's special tokens (Llama 3 adds BOS) | required |
| `--chat` | Render the prompt as one user message with the model's chat template (`chat_template.jinja` or `tokenizer_config.json`), add the generation prompt | off |
| `--max-new-tokens N` | Tokens to generate at most (1 .. 1048576); prompt + N must fit `max_position_embeddings` | 128 |
| `--ignore-eos` | Keep going past the model's end-of-sequence ids (`generation_config.json` list, else `config.json`), as the golden tests do | off |
| `--kv-cache KIND` | `paged` (16-token blocks through the KV manager's page table) or `contiguous` (one buffer per layer, the T11 reference). Both give the same tokens and bit-identical logits | paged |
| `--temperature T` | Sampling temperature in [0, 2]. 0 is greedy arg-max (ties to the lowest id) and ignores the other sampling flags | 0 |
| `--top-k K` | Keep the K most likely tokens; 0 is off | 0 |
| `--top-p P` | Keep the smallest set of tokens whose probability reaches P, in (0, 1]; 1 is off | 1 |
| `--min-p P` | Drop tokens below P times the top token's probability, in [0, 1]; 0 is off | 0 |
| `--seed N` | Random seed (0 .. 2^64-1). The same seed, prompt and flags give the same text on the same build and machine | random, printed as `seed` in the summary |
| `--stop TEXT` | Stop string, matched on the generated text; generation ends before it and it is not printed. Repeat the flag for several (at most 16, 1-256 bytes each) | none |
| `--cpu-simd` | SIMD level of the CPU kernels (`auto`, `scalar`, `avx2`, `avx512`, `neon`) | auto |
| `--dtype` | Only `auto` or `f32` today; `f16`/`bf16` exit 3 | auto |
| `--device` | Only `auto` or `cpu`, and both run on the CPU; `cuda:N`/`hip:N` exit 3. `ulie serve` uses the GPU | auto |

Output: the generated text on stdout, streamed as tokens arrive (a UTF-8 character split across
tokens is held until it is whole), a newline, then one JSON summary line:

```json
{"decode_ms":...,"decode_tokens_per_s":...,"device":"cpu","dtype":"f32","finish_reason":"length","gemm":"blas","generated_tokens":16,"kv_cache":"paged","prefill_ms":...,"prefill_tokens_per_s":...,"prompt_tokens":5,"seed":42}
```

`finish_reason` is `stop` (an end-of-sequence id, which is generated but not printed as text, or a
`--stop` string, which is not printed) or `length`. Sampling order, the seed rule and the
stop-string rules: [sampler module](../design/modules/sampler.md#as-built-t16-2026-12-01-branch-featt16-sampler).
While streaming, up to (longest stop string - 1) bytes are held back so a stop string split over
tokens is never printed. Logs (model loaded with its weight bytes and load time, kernels chosen) go to stderr.
Exit codes: 0 done, 2 bad flag (including a sampling value out of range), 3 unsupported dtype, 4 model, weights or tokenizer cannot be
loaded, 5 not enough memory for the weights, 1 other errors.

Memory: weights are widened to FP32 at load (Qwen3-0.6B: 2.4 GB), plus 224 KiB of KV cache per
token for Qwen3-0.6B. Speed depends on the BLAS library: build with OpenBLAS
([building](../developer-guide/building.md)); without it the built-in GEMM is much slower.

## 1b. `ulie serve` (built, T17)

The OpenAI-compatible HTTP server ([API](api.md)). It runs the T15 engine loop on the CPU in FP32:
**continuous batching** of up to `--max-num-seqs` requests with a `--max-num-batched-tokens` step
budget (long prompts are split into chunks), a paged KV cache of `--kv-cache-mib` MiB, and the T16
sampler. The startup log line `engine loop ready` shows how many KV tokens fit. With OpenBLAS a
request's text can differ in rare near-ties between running alone and in a batch, because OpenBLAS
results depend on how many rows a call has; `--force-impl gemm:blocked` makes them identical.

```sh
export ULIE_API_KEY="$(openssl rand -hex 24)"      # optional; without a key every route is open
ulie serve --model ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/<sha>
# ulie serve: listening on http://127.0.0.1:8000 (model Qwen/Qwen3-0.6B)
```

| Flag / key | Meaning | Default |
|---|---|---|
| `--model PATH`, `--tokenizer DIR` | Model folder or GGUF file (as `ulie generate`) | required |
| `--host`, `--port` | Listen address; port `0` picks a free port, printed on stdout | `127.0.0.1`, `8000` |
| `--served-model-name` | Name in `/v1/models`; requests must use it or omit `model` | `org/name` for a Hugging Face cache snapshot, else the name of the folder or GGUF file |
| `--api-key-file FILE` / `ULIE_API_KEY` | API keys (file: one per line). `--api-key` as a flag is refused | none (all routes open, logged at `warn`) |
| `--max-queue N` | Requests that may wait; one more gets 503 + `Retry-After` | `max-num-seqs` (64) |
| `--max-body-bytes`, `--max-model-len`, `--max-prompt-tokens`, `--max-output-tokens`, `--max-stop-strings`, `--max-stop-len`, `--max-messages` | Input limits; over a limit is 400 (413 for the body) | see [configuration](configuration.md) |
| `--drain-timeout-s N` | Time running requests get after SIGINT/SIGTERM | 30 |

The line `ulie serve: listening on http://HOST:PORT (model NAME)` goes to stdout once the port is
bound; logs go to stderr. A warning is logged when no key is set, and another when the host is not
a loopback address and no key is set.

`--fake-engine` (hidden from `--help`) serves a deterministic fake engine with a byte tokenizer and
no model. **It is for tests only** (the SDK ctest uses it); its replies are fixed test text.

## 1c. Run a GGUF file (CPU, RFC-0009)

`generate`, `serve`, `bench` and `selftest` also take a llama.cpp GGUF file in `--model`. The file gives
the weights. Everything about text comes from a folder with the Hugging Face files of the same model: the
folder of the GGUF file, or the one that `--tokenizer` names.

```sh
hf download Qwen/Qwen3-0.6B-GGUF Qwen3-0.6B-Q8_0.gguf --local-dir qwen3
hf download Qwen/Qwen3-0.6B tokenizer.json tokenizer_config.json generation_config.json --local-dir qwen3
ulie generate --model qwen3/Qwen3-0.6B-Q8_0.gguf --prompt "The capital of France is" --max-new-tokens 16
ulie serve --model qwen3/Qwen3-0.6B-Q8_0.gguf
```

| File in the folder | What it is for |
|---|---|
| `tokenizer.json` | Required |
| `tokenizer_config.json` or `chat_template.jinja` | The chat template (`--chat`, `/v1/chat/completions`). The one inside the GGUF file is never used; the log says when it differs |
| `generation_config.json` | The ids that end a text. Without it, ULIE takes the end ids of the GGUF file. The log line "gguf model" shows the ids and where they come from |

- **The two must belong together.** Each token of `tokenizer.json` must have the same id in the GGUF file.
  If not, the command stops with exit code 4 and names the first id that differs.
- **Which files run:** GGUF version 3, one file (not split), architecture `qwen3` without extra settings
  such as RoPE scaling, tensor types F32, F16, BF16, Q8_0, Q4_K, Q5_K and Q6_K. For any other file the
  message names the key or tensor that ULIE does not support (exit code 4).
- **Two or four dimensions per tensor.** Both forms load. llama.cpp writes four for every tensor since
  [pull request 31845](https://github.com/ggml-org/llama.cpp/pull/31845), merged on 2026-12-15; older files have only as many as needed.
- **CPU only for now.** `--device auto` takes the CPU, and warns when it found a GPU. `cuda:N` and `hip:N`
  stop with exit code 3.
- **Memory and speed.** ULIE widens the weights to FP32 at load. The text is exact for the file, but the
  model takes as much memory as from safetensors, and it is as slow: Qwen3-0.6B needs 2,274 MiB for the
  weights, whether the file has 610 MiB (Q8_0) or 378 MiB (Q4_K_M). Measured peak (2026-12-31, both files): 2,378 MiB for `generate` with 16 new
  tokens, 2,631 MiB for `serve` with `--kv-cache-mib 256`. Use this to check a file, not for speed.

**Memory check on the CPU, for both formats.** Before ULIE reads the weights, it compares them and the KV
cache with the free memory, or with the memory limit of the container or service it runs in. When they do
not fit, the command stops with exit code 5 and names a setting that fits (`kv-cache-mib` for `serve`,
`max-new-tokens` for `generate`). On macOS the check is skipped, and the log says so.

To compare a GGUF file with the tokens of llama.cpp: [test kit](../developer-guide/test-kit.md#2-ulie-selftest).

## 2. Start-up sequence (`ulie serve`)

| Step | What happens | If it fails |
|---|---|---|
| 1. Read settings | Flags, then env vars, then the config file, then defaults. Unknown keys are errors | Exit 2 before loading anything |
| 2. Detect devices | Same checks as `ulie doctor` | Exit 3 with "found / needed / fix" message |
| 3. Plan memory | On a GPU (T49): logs the bytes for weights, KV cache and workspace, the free memory, and the largest KV cache that fits ("memory plan"). On the CPU: the FP32 weights and the KV cache against the free memory or the limit of the container; not on macOS | Exit 5 if it cannot fit, with settings that fit |
| 4. Load model | Reads safetensors (memory-mapped), checks every tensor name, shape and dtype | Exit 4 naming the bad file or tensor |
| 5. Pick kernels | Fastest kernel each device supports; fallbacks are logged | Never fails for lack of a fast kernel |
| 6. Warm up | Runs a few steps to check the path | Exit 1 |
| 7. Ready | `/ready` returns 200; one start-up summary log line | n/a |

## 3. Shutdown

On SIGTERM or SIGINT (Ctrl+C), ULIE:

1. sets `/ready` to 503 and refuses new requests;
2. lets running requests finish, up to a drain timeout;
3. ends the rest with a final error event;
4. exits with code 0.

The default drain timeout is 30 s (`drain-timeout-s`). As built in T17: `/ready` turns 503
`draining`, new generation requests get 503 `draining` with `Retry-After`, running and queued
requests continue until the timeout, then the rest are cancelled (a stream gets a final error
event with code `draining`; a plain request gets 503), and the HTTP server stops. Steps 2 and 6 of
the start-up sequence (device check, warm-up) are not in the T17 server yet, and step 3 is not done
on the CPU.

## 4. Exit codes (planned, stable once released)

| Code | Meaning |
|---|---|
| 0 | Success, or clean shutdown |
| 1 | Runtime error (for `ulie serve`: the address cannot be bound) |
| 2 | Bad usage or bad setting |
| 3 | Unsupported platform, device or dtype; also a sub-command not implemented yet in this build (T04 placeholders print `not implemented yet (task Txx)`) |
| 4 | Model load failure (`ulie generate` since T11, `ulie serve` since T17) |
| 5 | Out of memory at start: the model or its KV cache does not fit (since T49) |
| 6 | Unrecoverable device error at run time (logged with the device id) |
| 7 | `selftest` or `bench` ran, but one or more checks failed |

## 5. Logs

- Logs go to **stderr** as one JSON object per line. Generated text from `ulie generate` goes to
  stdout.
- Every request has an id that appears in all its log lines.
- Prompts and outputs are **not** logged by default.
- The level is set with `--log-level` (see [configuration](configuration.md)).

## 6. Common tasks

| Task | Planned command |
|---|---|
| Serve on all interfaces | `ulie serve --model DIR --host 0.0.0.0 --port 8000` |
| Pick a GPU | `ulie serve --model DIR --device cuda:1` |
| Force the CPU | `ulie serve --model DIR --device cpu` |
| Limit concurrent requests | `ulie serve --model DIR --max-num-seqs 16` |
| See final settings without loading | `ulie serve --model DIR --print-config` (works since T04) |
| Check a new machine | `ulie doctor && ulie selftest` |

## Run it in a container

Three images, built from this repository (none is published yet): `ulie:cpu`, `ulie:cuda`, `ulie:rocm`.
They run as a non-root user and hold no model weights; the model folder is mounted read-only.

```sh
make images IMAGES=cpu
docker run --rm -p 127.0.0.1:8000:8000 -v /path/to/model:/models:ro ulie:cpu
```

GPU flags, settings, health check, compose file: [docker/README.md](../../docker/README.md).

## After v0.1.0

YAML config file (TOML works today), multi-GPU, worker process mode.
