# Configuration

**Owner:** Santhosh · **Status:** in progress (T04 keys built) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

> **Partly built (T04).** The keys in section 2 work today. The keys in section 3 are the design
> and arrive with their features. `ulie --help` prints the exact list of the binary you run.

## 1. One key, three spellings

Every setting is one key from one table in the code
([ADR-0013](../adr/0013-configuration-flags-env-yaml.md)), so the spellings cannot drift apart:

| Input | Example | Typical use |
|---|---|---|
| Flag | `--max-num-seqs 16` | Command line, scripts |
| Environment variable | `ULIE_MAX_NUM_SEQS=16` | Containers, services |
| Config file key (TOML) | `max-num-seqs = 16` | Kubernetes ConfigMaps, saved setups |

Precedence, lowest to highest: **default < config file < environment variable < flag**.

Rules:

- Key names use hyphens. The env name is `ULIE_` plus the key in upper case with underscores.
- The config file is named by `--config FILE`, or by `ULIE_CONFIG` when no `--config` is given.
- Unknown keys are errors in every source, and so are bad values, even in a layer that a higher
  layer overrides. ULIE names the key, the source and, when one is close, the nearest valid key,
  then exits with code 2 before doing anything else.
- Every environment variable that starts with `ULIE_` must be a key (or `ULIE_CONFIG`). Other
  variables are ignored.
- `--print-config` prints every key, its final value and where it came from, then exits.
  Secret values are shown as `<redacted>`.
- Secrets (API keys) come from an env var or a file, never a flag value. `api-key-file` is a path;
  the file is not read by the config code and its contents are never printed or logged.

## 2. Keys built in v0.1.0 (T04)

| Key | Env | Type | Default | Meaning |
|---|---|---|---|---|
| `log-level` | `ULIE_LOG_LEVEL` | `trace`, `debug`, `info`, `warn`, `error` | `info` | Lowest log level written |
| `log-format` | `ULIE_LOG_FORMAT` | `json`, `text` | `json` | Log lines: JSON for machines, text for people |
| `host` | `ULIE_HOST` | string | `127.0.0.1` | Address the server listens on |
| `port` | `ULIE_PORT` | int, 0-65535 | `8000` | HTTP port; `0` picks a free port and `ulie serve` prints it (T17) |
| `model` | `ULIE_MODEL` | path | none | The model: a Hugging Face folder (safetensors + config + tokenizer), or a GGUF file, which runs on the CPU (RFC-0009). A file is a GGUF model when it starts with the bytes `GGUF`, whatever its name. A folder that holds only GGUF files is an error that lists them: name one |
| `tokenizer` | `ULIE_TOKENIZER` | path | the folder of the GGUF file | Folder with the Hugging Face text files of a GGUF model: `tokenizer.json` (required), `tokenizer_config.json` or `chat_template.jinja`, and `generation_config.json`. With a safetensors folder it is an error (exit 2): that folder has its own files |
| `dtype` | `ULIE_DTYPE` | `auto`, `f32`, `f16`, `bf16` | `auto` | Weight and compute type. `auto` picks the best the device supports |
| `cpu-simd` | `ULIE_CPU_SIMD` | `auto`, `scalar`, `avx2`, `avx512`, `neon` | `auto` | CPU kernel SIMD level. `auto` picks the best the CPU runs; a level the CPU lacks falls back to the best one and logs a warning. For testing |
| `force-impl` | `ULIE_FORCE_IMPL` | `op:impl[,op:impl...]`, for example `gemm:blocked,rms_norm:scalar` | empty | Force the kernel of an op, for tests and A/B runs. Wins over `cpu-simd` for its op. An implementation the device cannot run, or a name the op does not have there, falls back to the best one and logs a warning; an unknown op or bad syntax is an error. Names per device: `ulie doctor` |
| `device` | `ULIE_DEVICE` | `auto`, `cpu`, `cuda:N`, `hip:N` | `auto` | Where the model runs (T25). `auto` takes the first GPU when the build has a GPU backend and a GPU is present, else the CPU, and logs the choice. A named device that is missing, or of a backend this build lacks, is an error at start-up. `ulie generate` runs on the CPU only: it refuses a named GPU. So does every command for a GGUF file, and with `auto` it takes the CPU. Weight storage on a GPU: `gpu-weight-dtype` |
| `gpu-weight-dtype` | `ULIE_GPU_WEIGHT_DTYPE` | `auto`, `f32`, `bf16`, `f16`, `int8`, `int4` | `auto` | How a GPU stores the model's large weights (projections, embedding, LM head; #59). `auto` takes `bf16` when the GPU has BF16 maths (NVIDIA Ampere and newer, AMD CDNA2/RDNA3 and newer), else `f16`, else `f32`, and logs the choice and the reason. 16-bit weights halve the bytes read per token, so decode runs up to twice as fast; GEMMs still sum in FP32, and activations, norms, biases and the KV cache stay FP32. `f32` is the reference path the golden tests use. `f16` refuses a model with a weight outside the FP16 range. `int8` (T39) quantises the layer projections while they load, in groups of 32 weights with one scale each; the embedding and the LM head stay in 16 bits. It takes about half the memory of `bf16`, is lossy, and is never picked by `auto`. A GPTQ or AWQ checkpoint (T47) keeps its INT4 projections: use `auto` or `int4`; other values are refused for it, and `int4` is refused for every other checkpoint |
| `max-num-seqs` | `ULIE_MAX_NUM_SEQS` | int, 1-1048576 | `64` | Most requests in one step |
| `max-num-batched-tokens` | `ULIE_MAX_NUM_BATCHED_TOKENS` | int, 1-16777216 | `2048` | Token budget per step (scheduler) |
| `split-kv-chunk` | `ULIE_SPLIT_KV_CHUNK` | int, 0-1048576 | `256` | GPU decode attention (ST7): a decode step whose longest context is over this many keys splits each context into ranges that run in parallel and are merged exactly (online softmax), so long contexts use the whole GPU. `0` turns it off (the one-block-per-head kernel, as before). Output is the same up to FP32 rounding |
| `decode-graphs` | `ULIE_DECODE_GRAPHS` | enum: `auto`, `on`, `off` | `auto` | GPU decode steps (ST1): record a step shape that comes back once as a CUDA or HIP graph and replay it with one launch, instead of launching every kernel. `auto` is on with CUDA and off with HIP (not tested on an AMD card yet). Each graph holds a few MiB of GPU memory, at most 16 are kept; if a capture fails, a warning is logged and steps run as with `off`. Output is the same either way |
| `gpu-kv-dtype` | `ULIE_GPU_KV_DTYPE` | enum: `f32`, `int8` | `f32` | How a GPU stores the KV cache (ST2, #70). `int8` keeps values in 8 bits, with one scale per token and KV head, and keys in FP16, so the same `kv-cache-mib` holds about 2.6 times as many tokens. It changes the logits slightly, so greedy text can differ from `f32`. Off until its quality bar is agreed. The CPU always uses `f32` and logs a warning when asked for `int8` |
| `kv-cache-mib` | `ULIE_KV_CACHE_MIB` | int, 1-1048576 | `2048` | Memory for the KV cache in MiB (the engine block pool, on the CPU or the GPU); with Qwen3-0.6B in FP32 one token takes 224 KiB, so 2048 MiB holds about 9,300 tokens across all running requests |
| `chunked-prefill` | `ULIE_CHUNKED_PREFILL` | enum: `on`, `off` | `on` | Split long prompts across engine steps so decodes keep running. `off` schedules each prompt whole; a request whose prompt plus `max_tokens` exceeds `max-num-batched-tokens` is then refused with 400. Output is the same either way |
| `prefix-caching` | `ULIE_PREFIX_CACHING` | enum: `on`, `off` | `on` | Reuse cached KV blocks when prompts share a prefix (for example the same system prompt), so the shared part is not computed again. Whole blocks only; the last prompt token is always computed. Output is the same either way |
| `api-key-file` | `ULIE_API_KEY_FILE` | path | none | File with the API key(s), one per line (`#` comments and blank lines skipped); enables `Authorization: Bearer` checks (T17) |
| `api-key` | `ULIE_API_KEY` | string, **secret** | none | One API key. **Environment only**: as a flag or a config file value it is refused (exit 2) with a message naming `ULIE_API_KEY` and `--api-key-file`. Shown as `<redacted>` (T17) |
| `served-model-name` | `ULIE_SERVED_MODEL_NAME` | string | repo id, or the name of the folder or GGUF file | Name in `/v1/models`; a request's `model` must equal it (T17) |
| `max-model-len` | `ULIE_MAX_MODEL_LEN` | int, 0-16777216 | `0` | Most tokens per sequence (prompt + output); `0` = the model's `max_position_embeddings`; capped by it (T17) |
| `max-body-bytes` | `ULIE_MAX_BODY_BYTES` | int, 1024-1073741824 | `8388608` | Largest request body; larger gets 413 (T17) |
| `max-queue` | `ULIE_MAX_QUEUE` | int, 0-1048576 | `0` | Most requests waiting for the engine; one more gets 503 + `Retry-After`; `0` = `max-num-seqs` (T17) |
| `admission-kv-percent` | `ULIE_ADMISSION_KV_PERCENT` | int, 0-100000 | `400` | Admission control (T40): the KV cache that all accepted requests together may need up to their `max_tokens`, in percent of the pool. One more gets 503 + `Retry-After`. Over 100 lets requests wait for blocks; one request counts as at most a quarter of the pool. `0` turns the check off, then only `max-queue` limits the queue |
| `max-prompt-tokens` | `ULIE_MAX_PROMPT_TOKENS` | int, 0-16777216 | `0` | Most prompt tokens; `0` = `max-model-len` (T17) |
| `max-output-tokens` | `ULIE_MAX_OUTPUT_TOKENS` | int, 0-16777216 | `0` | Largest `max_tokens`; `0` = `max-model-len` (T17) |
| `max-stop-strings` | `ULIE_MAX_STOP_STRINGS` | int, 0-1024 | `8` | Most `stop` strings per request (T17) |
| `max-stop-len` | `ULIE_MAX_STOP_LEN` | int, 1-65536 | `256` | Longest `stop` string, bytes (T17) |
| `max-messages` | `ULIE_MAX_MESSAGES` | int, 1-1048576 | `1024` | Most chat messages per request (T17) |
| `max-n` | `ULIE_MAX_N` | int, 1-128 | `8` | Most answers (`n`) per request (ST3), also capped by `max-num-seqs`. `1` turns `n` > 1 off (400) |
| `logprobs` | `ULIE_LOGPROBS` | enum: `on`, `off` | `on` | Answer requests that ask for log-probabilities (ST4). `off` refuses them with 400. Requests that do not ask are the same either way |
| `drain-timeout-s` | `ULIE_DRAIN_TIMEOUT_S` | int, 0-3600 | `30` | Seconds `ulie serve` lets running requests finish after SIGINT/SIGTERM (T17) |

Defaults for `max-num-seqs` and `max-num-batched-tokens` are starting points; the December test
runs set the final ones, recorded in the [changelog](../../CHANGELOG.md).

Command-line only: `--config FILE`, `--print-config`, `--help`, `-V/--version`.

## 3. Keys planned with their features

| Key | Type | Default (planned) | Meaning |
|---|---|---|---|
| `kv-block-size` | int | backend's preferred size | Tokens per KV block |
| `kv-memory-fraction` | float | to be measured | Share of free device memory for the KV pool |
| `allow-fallback` | bool | `true` | Use the next kernel when a fast one does not support the device (always logged) |
| `seed` | int | random | Default sampling seed |

## 4. Config file (TOML)

v0.1.0 reads TOML through CLI11 (ADR-0013 amendment of 2026-12-01). Only top-level
`key = value` lines: no tables (`[section]`), no arrays, no key twice. `version = 1` is optional;
any other version is an error.

```toml
# ulie.toml
version = 1
host = "0.0.0.0"
port = 8080
model = "/models/Qwen3-0.6B"
dtype = "bf16"
max-num-seqs = 16
log-format = "text"
```

```sh
ulie serve --config ulie.toml            # or: ULIE_CONFIG=ulie.toml ulie serve
```

## 5. Seeing the final settings

```sh
ULIE_MAX_NUM_SEQS=5 ulie serve --config ulie.toml --port 9002 --print-config
```

prints JSON with the value and the source (`default`, `file`, `env` or `flag`) of every key:

```json
{
  "config_file": "ulie.toml",
  "keys": {
    "log-level": { "value": "info", "source": "default" },
    "host": { "value": "0.0.0.0", "source": "file" },
    "port": { "value": 9002, "source": "flag" },
    "max-num-seqs": { "value": 5, "source": "env" }
  }
}
```

(Shortened here; the real output lists every key, one field per line.)

## 6. Settings for the test kit

| Key | Used by | Meaning |
|---|---|---|
| `output` | `selftest`, `bench` | Path of the results JSON |
| `suite` | `selftest` | `quick` (default) or `full` |
| `scenarios` | `bench` | Comma list of bench scenarios ([test kit](../developer-guide/test-kit.md)) |

## 7. Validation examples and exit codes

| Input | Result |
|---|---|
| `--max-num-seq 16` | Exit 2: `unknown flag --max-num-seq; did you mean --max-num-seqs?` |
| `ULIE_PORT=abc` | Exit 2: `port from environment variable ULIE_PORT must be an integer, got "abc"` |
| `ULIE_MAX_NUM_SEQ=4` | Exit 2: `unknown environment variable ULIE_MAX_NUM_SEQ; did you mean "ULIE_MAX_NUM_SEQS"? ...` |
| `max-num-seq = 4` in the file | Exit 2: `unknown key "max-num-seq" in config file "ulie.toml"; did you mean "max-num-seqs"?` |
| `--config missing.toml` | Exit 2: `config file "missing.toml" does not exist` |
| `--dtype bf16` on a GPU without BF16 (planned, T19) | Exit 3: device has no BF16, use `--dtype f16` or `auto` |

Exit codes of the program so far: 0 ok, 1 runtime error, 2 usage or setting error, 3 not
supported or not implemented yet (sub-commands whose task has not landed). Full table:
[running](running.md#4-exit-codes-planned-stable-once-released).

## After v0.1.0

YAML file (TOML is read today), per-request priority, KV dtype options (int8/FP8 KV), tensor-parallel settings.
