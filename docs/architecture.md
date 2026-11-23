# Architecture (planned)

High-level design for v1.0. It will change as the build teaches us things; changes are recorded in
[decisions.md](decisions.md).

## The request path
```
client ──HTTP/SSE──▶ API server ──▶ request queue ──▶ scheduler ──▶ model runner ──▶ backend kernels
   ▲                                                    │  ▲             │
   └──────────── streamed tokens ◀── detokenizer ◀──── sampler ◀─────────┘
                                                        │
                                          block manager (paged KV, prefix cache)
```

## Parts
| Part | Folder (planned) | Job |
|---|---|---|
| API server | `tinyserve/server/` | OpenAI-style endpoints, streaming, cancellation, metrics endpoint |
| Engine loop | `tinyserve/engine/` | One loop: schedule → run one step → sample → stream out → repeat |
| Scheduler | `tinyserve/engine/scheduler.py` | Picks which requests run this step: continuous batching, chunked prefill, preemption |
| Block manager | `tinyserve/cache/` | Owns the KV block pool, block tables, prefix hashes, reference counts, LRU freeing |
| Model runner | `tinyserve/runner/` | Builds the batch tensors, runs the model, owns GPU graph capture and replay |
| Models | `tinyserve/models/` | GPT-2 and Llama-family layers written in the engine, loading safetensors |
| Kernels | `tinyserve/kernels/` | Triton kernels; each with a `reference.py` twin in plain PyTorch |
| Backends | `tinyserve/backends/` | `cuda`, `rocm`, `reference`: picks kernels and settings per device |
| Sampling | `tinyserve/sampling/` | Temperature, top-k, top-p, min-p, seeds, stop strings |
| Benchmarks | `benchmarks/` | Load generator, offline throughput, kernel micro-benchmarks, vLLM comparison |
| Results | `results/<version>/` | Raw numbers + `environment.json` for every published claim |

## Key design choices (first draft)
1. **Python + Triton first, C++/CUDA only where it proves something.** Engines like vLLM spend most of their time in kernels, and the host-side Python cost is hidden with GPU graphs and batching. This keeps the project buildable by one person, and the profiles will show whether the Python overhead matters.
2. **Single process, one engine loop.** The API runs in the same process on asyncio, and the engine loop runs in its own thread. Splitting into processes (as vLLM does) is a later step, done only if profiles show the API slowing the loop.
3. **The block size is a setting** (default 16 tokens, the same as vLLM's default), so its effect can be measured.
4. **Every kernel has a reference twin.** Tests compare the two, and the `reference` backend is the fallback on Tier 3 platforms.
5. **No vendor code outside backends/.** This keeps NVIDIA and AMD on one codebase.

## Prior work to study (credit in every write-up)
| Source | What to learn from it |
|---|---|
| vLLM paper (Kwon et al. 2023, PagedAttention) | Block tables, memory waste numbers, preemption |
| Orca (Yu et al. 2022) | Iteration-level scheduling (continuous batching) |
| FlashAttention 1/2 (Dao et al.) | Tiled attention, online softmax |
| SGLang (Zheng et al. 2023, RadixAttention) | Prefix sharing |
| Sarathi-Serve (Agrawal et al. 2024) | Chunked prefill, stall-free scheduling |
| KIVI (Liu et al. 2024) | int8/2-bit KV quantisation, per-channel keys |
| nano-vllm, mini-sglang | Small readable engines: how much fits in a few thousand lines |
| Triton tutorials (fused softmax, matmul, fused attention) | How to write and tune the kernels |
