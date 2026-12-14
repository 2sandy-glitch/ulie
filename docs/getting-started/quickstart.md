# Quickstart

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-14 · **Applies to:** v0.1.0 (December 2026)

> Tested with v0.1.0 on Linux with an NVIDIA RTX A4000 and Qwen3-0.6B. v0.1.0 is built from source
> ([installation](installation.md)) and loads safetensors weights in FP32.

## 1. What you will do

| Step | Result |
|---|---|
| 1. Install ULIE | One `ulie` binary ([installation](installation.md)) |
| 2. Get a model | A Hugging Face model folder in safetensors format |
| 3. Check the machine | `ulie doctor` lists your devices and chosen kernels |
| 4. Generate text | `ulie generate` prints a reply, no server needed |
| 5. Start the server | `ulie serve` answers OpenAI-style requests |
| 6. Send a request | `curl` or any OpenAI client |

## 2. Get a model

The first reference model is **Qwen3-0.6B**. It is small enough for a laptop CPU.

```sh
# any tool that downloads a Hugging Face repo works; ULIE itself has no Python at run time
huggingface-cli download Qwen/Qwen3-0.6B --local-dir ./models/qwen3-0.6b
```

Other planned models: [models](../user-guide/models.md).

## 3. Check the machine

```sh
ulie doctor
```

It prints the OS, CPU and SIMD level, RAM, each GPU with its architecture, memory and features,
and which kernel ULIE will use for each operation. See [test kit](../developer-guide/test-kit.md).

## 4. Generate text without a server

```sh
ulie generate --model ./models/qwen3-0.6b --chat --max-new-tokens 64 \
  --prompt "Explain paged KV cache in one sentence."
```

`--chat` wraps the prompt in the model's chat template; leave it out for plain text completion.
Text goes to stdout, then one JSON line with timings. Logs go to stderr as JSON lines.
`ulie generate` runs on the CPU; build with OpenBLAS for usable speed
([building](../developer-guide/building.md)). `ulie serve` uses the GPU when the build has one.

## 5. Start the server

```sh
ulie serve --model ./models/qwen3-0.6b --port 8000
```

The server is ready when `GET /ready` returns 200. It runs on the first GPU when the build has a
GPU backend, otherwise on the CPU (`--device` chooses). The model id is the one in the model's
folder, here `Qwen/Qwen3-0.6B` (`GET /v1/models` lists it); `--served-model-name` sets another.

## 6. Send a request

```sh
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B",
       "messages": [{"role": "user", "content": "Hello"}],
       "stream": true}'
```

Any OpenAI-compatible client works by pointing its base URL to `http://localhost:8000/v1`.
Endpoint details: [API](../user-guide/api.md).

## Troubleshooting

| Symptom | First thing to do |
|---|---|
| ULIE refuses to start | Read the one-line message: it says what was found, what is needed and how to fix it |
| Slower than expected | Run `ulie doctor` and check which kernels fell back |
| Output looks wrong | Run `ulie selftest`, then file a "wrong output" issue |

More: [running](../user-guide/running.md), [hardware](../user-guide/hardware.md).
