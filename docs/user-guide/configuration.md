# Configuration

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

> **Planned for v0.1.0.** Keys and defaults are the design. Final defaults are set when each
> feature lands and is measured. `ulie serve --help` will be the generated, exact list.

## 1. One key, two spellings

Every setting is one key with two spellings in v0.1.0 ([ADR-0013](../adr/0013-configuration-flags-env-yaml.md)):

| Input | Example | Typical use |
|---|---|---|
| Flag | `--max-num-seqs 16` | Command line, scripts |
| Environment variable | `ULIE_MAX_NUM_SEQS=16` | Containers, services |

Rules:

- Precedence: flag > environment variable > default.
- Key names use hyphens. The env name is `ULIE_` plus the key in upper case with underscores.
- Unknown keys and bad values are errors. ULIE names the key and the nearest valid key and exits
  with code 2 before loading the model.
- `--print-config` prints every key, its final value and where it came from, with secrets masked.
- Secrets (API keys) come from an env var or a file, never a flag value.

A YAML config file (`--config`) is designed in ADR-0013 and planned after v0.1.0.

## 2. Main keys (planned)

| Key | Type | Default (planned) | Meaning |
|---|---|---|---|
| `model` | path | required | Local model folder (safetensors + config + tokenizer) |
| `served-model-name` | string | folder name | Name shown in `/v1/models` and accepted in requests |
| `host` | string | `127.0.0.1` | Address to listen on |
| `port` | int | `8000` | HTTP port |
| `device` | string | `auto` | `auto`, `cpu`, `cuda:N`, `hip:N` |
| `dtype` | enum | `auto` | Weight/compute type: `auto`, `fp32`, `fp16`, `bf16`. `auto` picks the best the device supports |
| `max-model-len` | int | from model config | Longest prompt + output per request |
| `max-num-seqs` | int | to be measured | Most requests in one step |
| `max-num-batched-tokens` | int | to be measured | Token budget per step (scheduler) |
| `kv-block-size` | int | backend's preferred size | Tokens per KV block |
| `kv-memory-fraction` | float | to be measured | Share of free device memory for the KV pool |
| `enable-prefix-caching` | bool | `true` | Reuse KV blocks for shared prompt prefixes |
| `enable-chunked-prefill` | bool | `true` | Split long prompts across steps |
| `allow-fallback` | bool | `true` | Use the next kernel when a fast one does not support the device (always logged) |
| `api-key-file` | path | none | File with one or more API keys; enables `Authorization: Bearer` checks |
| `log-level` | enum | `info` | `trace`, `debug`, `info`, `warn`, `error` |
| `seed` | int | random | Default sampling seed |

Values marked "to be measured" get defaults from the December test runs, recorded in the
[changelog](../../CHANGELOG.md).

## 3. Settings for the test kit

| Key | Used by | Meaning |
|---|---|---|
| `output` | `selftest`, `bench` | Path of the results JSON |
| `suite` | `selftest` | `quick` (default) or `full` |
| `scenarios` | `bench` | Comma list of bench scenarios ([test kit](../developer-guide/test-kit.md)) |

## 4. Validation examples

| Input | Result |
|---|---|
| `--max-num-seq 16` | Exit 2: unknown key `max-num-seq`, did you mean `max-num-seqs`? |
| `--dtype bf16` on a GPU without BF16 | Exit 3: device has no BF16, use `--dtype fp16` or `auto` |
| `ULIE_PORT=abc` | Exit 2: `port` from env must be an integer |

## After v0.1.0

YAML file, per-request priority, KV dtype options (int8/FP8 KV), tensor-parallel settings.
