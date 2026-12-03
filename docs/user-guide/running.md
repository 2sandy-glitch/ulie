# Running ULIE

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

> **Planned for v0.1.0.** Command names and behaviour below are the design. Flags may change until
> the code lands; [configuration](configuration.md) is the source of truth for keys.

## 1. Commands

| Command | What it does | Loads a model |
|---|---|---|
| `ulie serve` | Starts the HTTP server ([API](api.md)) | Yes |
| `ulie generate` | Generates text for one prompt or a file of prompts, then exits. Used for correctness checks | Yes |
| `ulie doctor` | Reports OS, CPU, GPUs, capabilities and chosen kernels | No |
| `ulie selftest` | Runs built-in correctness checks against locked golden outputs | Small built-in model or the given one |
| `ulie bench` | Runs the standard micro-benchmarks and writes a results JSON | Yes |
| `ulie --version` | Prints version, git commit, backends compiled in and their targets | No |

`doctor`, `selftest` and `bench` form the portable test kit: see
[developer-guide/test-kit.md](../developer-guide/test-kit.md).

## 2. Start-up sequence (`ulie serve`)

| Step | What happens | If it fails |
|---|---|---|
| 1. Read settings | Flags, then env vars, then the config file, then defaults. Unknown keys are errors | Exit 2 before loading anything |
| 2. Detect devices | Same checks as `ulie doctor` | Exit 3 with "found / needed / fix" message |
| 3. Plan memory | Prints weights + KV + workspace estimate | Exit 5 if it cannot fit, with suggested fixes |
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

The default drain timeout is decided when the server lands.

## 4. Exit codes (planned, stable once released)

| Code | Meaning |
|---|---|
| 0 | Success, or clean shutdown |
| 1 | Runtime error |
| 2 | Bad usage or bad setting |
| 3 | Unsupported platform, device or dtype; also a sub-command not implemented yet in this build (T04 placeholders print `not implemented yet (task Txx)`) |
| 4 | Model load failure |
| 5 | Out of memory at start |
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

## After v0.1.0

Docker images (v0.2), YAML config file (TOML works today), multi-GPU, worker process mode.
