# CUDA graphs and HIP graphs

| Field | Value |
|---|---|
| Topic | CUDA/HIP graphs: launch overhead, capture per batch size, piecewise graphs, torch.compile interplay |
| Written | 2026-11-26 |
| For | ULIE owner (learning inference engineering) |
| Related ULIE docs | [architecture](../../../design-history/architecture.md) 4.3 (row "CUDA/HIP graphs"), [recommended-stack](../../recommended-stack.md) section 3, [quantization-and-optimization](../../domains/quantization-and-optimization.md) section 7, [nfr](../../../nfr.md) NFR-P19 and NFR-P27, [milestones](../../../design-history/milestones.md) M4 / E4.3, [ADR-0005](../../../adr/0005-backend-abstraction.md), [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md), [ADR-0017](../../../adr/0017-token-budget-step-scheduler.md), [ADR-0021](../../../adr/0021-testing-and-benchmarking-approach.md) |
| Sibling notes | [continuous-batching](continuous-batching.md), [paged-attention](paged-attention.md), [flashinfer](flashinfer.md), [speculative-decoding](speculative-decoding.md) |
| Evidence rule | Claims carry a link and "(checked 2026-11-26)". "Unverified" means I could not confirm it in a primary source today. Numbers marked "estimate" are my own arithmetic |

## 1. Plain-English summary

- A decode step of an LLM is **hundreds of small GPU kernels**: norm, matmul, RoPE, attention,
  add, and so on, for every layer.
- Normally the CPU **launches** each kernel one by one. Each launch costs a few microseconds of CPU
  time, plus a small gap on the GPU between kernels.
- When the kernels are tiny (small model, small batch, fast GPU), the GPU finishes a kernel before
  the CPU has sent the next one. The GPU sits idle. The step is **launch-bound**, not memory- or
  compute-bound.
- A **CUDA graph** records the whole sequence of launches once ("capture"). Later the CPU sends the
  whole recording with **one call** ("replay"). HIP graphs are the same thing on AMD.
- The catch: a replay repeats **exactly** the same kernels with the **same arguments, pointers and
  grid sizes**. Shapes cannot change. So engines capture **one graph per batch size** (a "bucket")
  and pad the real batch up to the nearest bucket.
- Parts that cannot be captured (often attention with variable lengths) stay **eager**. Graphs
  around them are "piecewise" graphs.
- Gains are large for small models on fast GPUs at batch 1 (llama.cpp: up to 1.2x; Python engines
  much more), and small for big models or big batches.
- ULIE plans decode graphs per batch-size bucket in **M4 (E4.3)**, measured on and off (NFR-P19).

**Everyday analogy.** Eager launching is a chef reading a recipe aloud to a kitchen helper, one line
at a time. The helper is fast and keeps waiting for the next line. A CUDA graph is handing the
helper the whole printed recipe card once. The card only works for the same dish and the same
number of plates. For 3 plates or 7 plates you need different cards, so you print cards for 1, 2,
4, 8 plates and round up (cook 8 portions when 7 are ordered).

## 2. The problem it solves

### 2.1 Launch overhead, measured

NVIDIA's first CUDA graphs blog timed 20 tiny kernels per step on a V100 with CUDA 10.1
([NVIDIA blog, Alan Gray, 2019-09-05](https://developer.nvidia.com/blog/cuda-graphs/), checked 2026-11-26):

| Way of launching | Time per kernel | Kernel itself |
|---|---|---|
| Launch + sync after each kernel | 9.6 us | 2.9 us |
| Launches queued back to back (sync once per step) | 3.8 us | 2.9 us |
| CUDA graph | 3.4 us | 2.9 us |
| One-off: create + instantiate the graph | ~400 us total | - |

Two lessons. First, a sync after every kernel is the worst case (3.3x the kernel time). Second, even
back-to-back launches leave ~0.9 us of overhead per kernel, and the graph removes about half of it.
The first graph launch was about 33% slower than later ones (same source).

### 2.2 Why LLM decode hits it

- Decode does one token per request per step. Each kernel does very little work.
- The number of kernels does **not** shrink with the model. A 0.6B model and a 70B model with the
  same layer count launch about the same number of kernels; the 0.6B kernels are just much shorter.
- Python engines (vLLM, SGLang) add tens of microseconds of Python and PyTorch dispatch per op. Their
  CPU side is far slower than a C++ engine's, so graphs matter even more for them.
- llama.cpp (C++) still saw up to 1.2x at batch 1 from graphs, mostly on small models and fast GPUs
  ([NVIDIA llama.cpp blog, 2024-08-07](https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs/), checked 2026-11-26).

### 2.3 Numbers on ULIE's first model (estimate)

Qwen3-0.6B: 28 layers, hidden 1024, 16 query heads, 8 KV heads, head_dim 128, MLP 3072, vocab
151,936, tied embeddings ([config.json](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json), checked 2026-11-26).
Section 3.4 works it out; the short answer:

| GPU | Weight read per decode step (FP16) | ~400 launches x 4 us CPU | Who limits the step? |
|---|---|---|---|
| T4 (320 GB/s) | ~5.0 ms | ~1.6 ms | Memory (graphs help a little) |
| H100 SXM (3.35 TB/s) | ~0.48 ms | ~1.6 ms | **Launches** (graphs help a lot) |

That is the whole story of "biggest on small models and fast GPUs".

## 3. How it works, step by step

### 3.1 The three phases (CUDA API)

The CUDA programming guide splits graph work into **definition, instantiation and execution**.
Set-up cost is paid once at instantiation; the executable graph can then be launched many times
cheaply ([CUDA Programming Guide, CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html), checked 2026-11-26).

```
// 1. define, by recording a stream (stream capture)
cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  forward_decode(batch_bucket, s);      // the same launches as eager mode
cudaStreamEndCapture(s, &graph);        // nothing ran on the GPU yet

// 2. instantiate (slow, once per bucket)
cudaGraphInstantiate(&exec, graph, 0);

// 3. every step: copy new inputs into the SAME buffers, then replay
cudaMemcpyAsync(d_input_ids, h_ids, n * 4, cudaMemcpyHostToDevice, s);
cudaGraphLaunch(exec, s);
```

HIP has the same calls with a `hip` prefix: `hipStreamBeginCapture`, `hipStreamEndCapture`,
`hipGraphInstantiate`, `hipGraphLaunch` ([ROCm HIP graphs guide](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/hipgraph.html), checked 2026-11-26).
So one `#define` layer covers both (ULIE spike S2, [s2-cuda-hip-one-source](../../../spikes/s2-cuda-hip-one-source.md)).

### 3.2 What is frozen at capture

Everything a kernel launch carries is frozen:

| Frozen | Consequence for an LLM engine |
|---|---|
| Kernel choice | No "if seq_len > 4096 pick kernel B" on the CPU between replays |
| Grid and block sizes | Grid sized from batch size is fine (one graph per bucket); grid sized from **sequence length** is not |
| Pointer arguments | Inputs, outputs, KV pool, block tables must live at **fixed addresses** |
| Scalar arguments | `seq_len`, `num_tokens` passed by value are baked in; pass them through a device buffer instead |
| Library calls | cuBLAS picks its algorithm at capture; it must not allocate or sync during capture |

Rules from the guide and PyTorch docs: no synchronous calls on the capturing stream, no
`cudaMalloc`/`cudaFree` (use async or pre-allocated memory), no `.item()`-style CPU reads, and every
forked stream must rejoin the origin stream or the capture fails
([CUDA guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html);
[PyTorch CUDA semantics, CUDA Graphs](https://docs.pytorch.org/docs/2.15/notes/cuda.html), both checked 2026-11-26).
CPU work inside the captured region is **not** recorded and is silently skipped on replay.

### 3.3 Variable data without re-capture

Three ways to feed a graph new data each step:

1. **Static buffers + copy in.** Copy token ids, positions, block tables, sequence lengths into
   fixed device buffers before replay. Kernels read lengths from memory, not from launch arguments.
   This is what vLLM, SGLang, TensorRT-LLM and LMDeploy do.
2. **Patch nodes.** `cudaGraphExecKernelNodeSetParams` changes one kernel node's arguments;
   `cudaGraphExecUpdate` swaps in a new graph with the **same topology** and new parameters. Topology
   or node-type changes need re-instantiation ([CUDA guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html), checked 2026-11-26).
   llama.cpp patches the KV-cache kernel parameters that change every token
   ([NVIDIA llama.cpp blog](https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs/), checked 2026-11-26).
3. **Conditional nodes.** IF / WHILE nodes (CUDA 12.3 or 12.4; sources disagree) and SWITCH (12.8)
   pick a body graph from a device-side value ([NVIDIA blog, conditional nodes](https://developer.nvidia.com/blog/dynamic-control-flow-in-cuda-graphs-with-conditional-nodes), checked 2026-11-26).
   No mainstream LLM engine relies on these today (unverified); not a v1 tool.

### 3.4 Worked example: Qwen3-0.6B decode, batch 1 (estimate)

**Weight bytes read per step.** Per layer:

```
attention: q 1024x2048 + k 1024x1024 + v 1024x1024 + o 2048x1024 = 6.29 M params
MLP:       gate + up + down = 3 x 1024 x 3072                     = 9.44 M params
per layer = 15.73 M;  x 28 layers = 440 M params
lm_head (tied, 151936 x 1024)                                     = 156 M params
total read per step ~ 596 M params x 2 bytes = 1.19 GB
```

**Memory time.** T4 peak 320 GB/s; assume ~75% achieved (240 GB/s): 1.19 / 240 = **~5.0 ms**.
H100 SXM 3.35 TB/s at 75% (~2.5 TB/s): **~0.48 ms**.

**Kernel count** in a simple unfused engine, per layer: RMSNorm, QKV GEMM, q-norm, k-norm (Qwen3 has
QK-norm), RoPE, KV write, attention, O GEMM, residual add, RMSNorm, gate_up GEMM, SiLU x mul, down
GEMM, residual add = **14**. Times 28 = 392, plus embedding, final norm, lm_head, sampling (~6):
**~400 launches per step**.

**Launch time.** CPU cost of `cudaLaunchKernel` is a few microseconds; take 4 us (estimate, in line
with the 3.8 us queued figure in 2.1). 400 x 4 us = **1.6 ms of CPU per step**. Plus ~0.5-1 us GPU
gap per kernel even when queued: 400 x 0.7 us = **~0.3 ms** of GPU idle (estimate).

**Outcome.**

| | T4 | H100 |
|---|---|---|
| GPU work | 5.0 ms | 0.48 ms |
| CPU launch time | 1.6 ms (hidden: CPU runs ahead) | 1.6 ms (**exposed**) |
| Eager step | ~5.3 ms (work + gaps) | ~1.6-1.9 ms (CPU-bound) |
| Graph step (one launch ~10 us + inputs copy) | ~5.0 ms | ~0.5 ms |
| Speed-up | **~1.06x** | **~3x** |

On the T4 the GPU is the slow side, so graphs only remove the inter-kernel gaps. On the H100 the
CPU is the slow side, and graphs remove almost all of it. Fusions (section 9) cut the 400 kernels to
~250 and help both cases. For a C++ engine, also note: anything else the CPU does per step
(scheduler, sampling on host, detokenize) adds to the exposed time unless it overlaps.

### 3.5 Batch-size buckets and padding

One graph serves one shape. Engines capture a list of batch sizes and **pad up**:

- vLLM default list: `[1, 2, 4] + range(8, 256, 8) + range(256, max+1, 16)`, with `max` capped at
  512 by default (1024 on data-centre Blackwell)
  ([vLLM CompilationConfig](https://docs.vllm.ai/api/vllm/config/compilation.html), checked 2026-11-26).
  With max 512 that is 3 + 31 + 17 = **51 graphs** (estimate from the formula).
- TensorRT-LLM: `batch_sizes` list or `max_batch_size` (default 128); `enable_padding` rounds a
  batch up to the nearest captured size, "usually a net win"
  ([DecodeCudaGraphConfig](https://nvidia.github.io/TensorRT-LLM/latest/llm-api/reference/DecodeCudaGraphConfig.html), checked 2026-11-26).

Worked example: 9 running requests pad to bucket 16. Seven dummy rows. In memory-bound decode the
weight read is shared, so the extra cost is a little KV and compute: small. Without a bucket for
9..16 the engine would run eager, which on a fast GPU is far worse. Larger than the top bucket:
fall back to eager (vLLM dispatcher returns `NONE`).

Dummy rows must be harmless: they point at a scratch KV block, length 1, and their outputs are
discarded.

### 3.6 Piecewise graphs

Attention with variable sequence lengths, mixed prefill+decode batches and ragged prompts is hard to
freeze. The fix: **split the forward pass at attention**. Capture the pieces between attention calls
as graphs; run attention eagerly in the gaps.

```
[graph: embed .. qkv .. rope] -> attention (eager) -> [graph: o_proj .. mlp .. next qkv] -> attention (eager) -> ...
```

28 layers give ~29 graph pieces and 28 eager calls per step: far fewer launches than 400, but more
than 1. Pieces are keyed by **total token count**, not batch size, because the non-attention ops only
see a flat `[num_tokens, hidden]` tensor. This is why piecewise graphs also work for **prefill and
mixed batches**.

### 3.7 torch.compile interplay (Python engines)

- vLLM's piecewise graphs came from its `torch.compile` integration: Dynamo traces the model into
  one FX graph, splits it at `splitting_ops` (attention by default), and a wrapper captures each
  piece ([vLLM CUDA graphs design](https://docs.vllm.ai/en/latest/design/cuda_graphs.html), checked 2026-11-26).
- Later vLLM decoupled full-graph capture from compilation: full graphs no longer need compile.
- Fusion passes that need the whole graph (e.g. attention + quant) set `splitting_ops=[]`, which
  turns piecewise off and forces FULL graphs (same source).
- SGLang measured that `torch.compile` is **78-86% of prefill-graph set-up time** (90 s on a 235B
  MoE), and built a compile-free "breakable CUDA graph" that captures 3.8-5.2x faster
  ([LMSYS blog, 2026-08-17](https://www.lmsys.org/blog/2026-08-17-advanced-cuda-graph), checked 2026-11-26).
- TensorRT-LLM's prefill ("piecewise") graphs also enable torch.compile; a `breakable` backend
  without compile is experimental ([TRT-LLM Torch Compile & Prefill CUDA Graph](https://nvidia.github.io/TensorRT-LLM/1.4.0rc1/features/torch_compile_and_piecewise_cuda_graph.html), checked 2026-11-26).

**For ULIE (C++, no Python):** none of this applies directly. ULIE splits by hand: the model runner
already knows where attention is. The lesson to keep is the *split point*, not the compiler.

## 4. Key papers and history

| Year | Event | Source |
|---|---|---|
| 2018 | CUDA 10 introduces CUDA graphs | [NVIDIA blog 2019](https://developer.nvidia.com/blog/cuda-graphs/) |
| 2019 | "Getting started with CUDA graphs": 3.8 -> 3.4 us per kernel on V100 | same |
| 2021 | PyTorch 1.10 adds `torch.cuda.graph` (beta) | [PyTorch CUDA notes](https://docs.pytorch.org/docs/2.15/notes/cuda.html) (version date unverified) |
| 2023 | vLLM adds decode CUDA graphs per batch size (`enforce_eager` turns them off) | vLLM repo history (unverified date) |
| 2023-24 | CUDA 12.3/12.4 conditional IF/WHILE nodes; 12.8 adds SWITCH and IF/ELSE | [NVIDIA conditional nodes blog](https://developer.nvidia.com/blog/dynamic-control-flow-in-cuda-graphs-with-conditional-nodes) |
| 2024-08 | llama.cpp graphs on by default at batch 1, up to 1.2x | [NVIDIA llama.cpp blog](https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs/) |
| 2024-25 | vLLM V1 piecewise graphs via torch.compile; then FULL_AND_PIECEWISE default (PR #20059) | [vLLM design doc](https://docs.vllm.ai/en/latest/design/cuda_graphs.html), [PR #20059](https://github.com/vllm-project/vllm/pull/20059) |
| 2025 | PyGraph paper: compiler support for graphs in PyTorch, "more than doubles the benefit" over PyTorch 2 on 25 workloads | [arXiv 2503.19779](https://arxiv.org/abs/2503.19779) |
| 2026 | SGLang breakable CUDA graphs for prefill; llama.cpp flips `GGML_HIP_GRAPHS` on by default (#22254, date unverified) | [LMSYS blog](https://www.lmsys.org/blog/2026-08-17-advanced-cuda-graph), [llama.cpp b8893 notes](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b8893) |

## 5. How engines implement it

| Engine | What is captured | Keyed by | Attention handling | Switch | Source pointers |
|---|---|---|---|---|---|
| vLLM (V1) | Default `FULL_AND_PIECEWISE`: full graph for uniform decode, piecewise for prefill/mixed | Request count (decode), token count (others); `[1,2,4]+8-step+16-step` up to 512 | Per backend `AttentionCGSupport`: FA3 and Triton ALWAYS; FA2 UNIFORM_BATCH; FlashInfer UNIFORM_SINGLE_TOKEN_DECODE | `cudagraph_mode`, `enforce_eager`, `cudagraph_capture_sizes`, `max_cudagraph_capture_size` | `vllm/compilation/cuda_graph.py` (`CUDAGraphWrapper`), `vllm/v1/worker/gpu/cudagraph_utils` (`CudaGraphManager`), `vllm/config/compilation.py` ([design doc](https://docs.vllm.ai/en/latest/design/cuda_graphs.html)) |
| SGLang | Decode graphs up to `--cuda-graph-max-bs`; prefill via breakable graphs (default) or torch.compile piecewise | Batch size (decode), token buckets (prefill) | `@eager_on_graph` breaks the graph around eager ops | `--cuda-graph-max-bs`, `--disable-piecewise-cuda-graph`, `--cuda-graph-backend-prefill`, `--debug-cuda-graph` | `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py`, `prefill_cuda_graph_runner.py`, `base_cuda_graph_runner.py`, `cuda_graph_buffer_registry.py` ([LMSYS blog](https://www.lmsys.org/blog/2026-08-17-advanced-cuda-graph); [SGLang PCG docs](https://docs.sglang.io/docs/advanced_features/piecewise_cuda_graph)) |
| TensorRT-LLM (PyTorch flow) | Generation-phase graphs; prefill piecewise via torch.compile (`prefill_cuda_graph_backend: piecewise`) | `batch_sizes` / `max_batch_size` (default 128); prefill by token count, padding required | Attention eager in piecewise mode | `cuda_graph_config`, `enable_padding` | `tensorrt_llm/llmapi/llm_args.py` (`DecodeCudaGraphConfig`) ([docs](https://nvidia.github.io/TensorRT-LLM/latest/llm-api/reference/DecodeCudaGraphConfig.html), [prefill graphs](https://nvidia.github.io/TensorRT-LLM/1.4.0rc1/features/torch_compile_and_piecewise_cuda_graph.html)) |
| llama.cpp (ggml-cuda) | The ggml compute graph, as a series of CUDA graphs (chunks of 512 nodes by default) | ggml graph identity; node properties compared each step | Kernel params that change per token are patched; `cudaGraphExecUpdate`, re-instantiate on failure | `GGML_CUDA_DISABLE_GRAPHS=1`, `GGML_CUDA_GRAPH_CHUNK_SIZE`; `GGML_HIP_GRAPHS` build option | `ggml/src/ggml-cuda/graph.cuh` (`ggml_cuda_graph::is_enabled`), `ggml-cuda.cu` (`ggml_cuda_graph_update_required`, `ggml_cuda_graph_update_executable`) ([raw source](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cuda/graph.cuh)) |
| LMDeploy (PyTorch engine) | Full graph for supported decode; piecewise graph plans for prefill, built only at start-up | Decode key (batch); prefill by 512-token stride up to `piecewise_cudagraph_max_tokens` | Eager steps between graph steps (`GraphStep` / `EagerStep` plan) | `eager_mode` | `lmdeploy/pytorch/backends/cuda/graph_runner/` (`full_graph.py`, `piecewise.py`, `README.md`) ([README](https://raw.githubusercontent.com/InternLM/lmdeploy/main/lmdeploy/pytorch/backends/cuda/graph_runner/README.md)) |

All rows checked 2026-11-26. Things worth copying:

- **llama.cpp** shows a C++ engine can do it with plain CUDA APIs, and that freed buffers invalidate
  captured graphs (`invalidate_cuda_graphs()` in its pool code). It also evicts graphs idle for 10 s.
- **vLLM** shows the per-backend support level: the attention kernel decides how much can be captured.
- **SGLang** shares **one memory pool across all captured shapes** and one max-sized output buffer.
- **LMDeploy** never captures during serving: all graphs are built at start-up, so no surprise
  latency spikes later.

## 6. Hardware and software requirements

| Item | Requirement | ULIE impact |
|---|---|---|
| NVIDIA | Any GPU with CUDA 10+; T4 (sm75) fine | Works on Kaggle T4 |
| Conditional nodes | CUDA 12.3/12.4+ (IF/WHILE), 12.8+ (SWITCH) | Not needed in v1 |
| AMD | HIP graphs in ROCm; docs called the API beta in some releases and "not all CUDA graph features" supported ([ROCm HIP graphs](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/hipgraph.html)) | Test on MI300X at milestone; keep an off switch |
| Memory | Activations at fixed addresses for the largest bucket; per-graph instance memory | ULIE's workspace arena already gives fixed addresses |
| Libraries | cuBLAS/hipBLAS must be capture-safe: workspace set up front, no allocation in capture | Set cuBLAS workspace explicitly before capture |
| Kernels | No host sync, no device malloc, lengths read from device memory | Own kernels designed this way from M2 |
| CPU | Graphs help most when the CPU is slow relative to the GPU | Rented fast GPUs benefit more than T4 |

## 7. Measured gains, and when it does NOT help

| Setting | Gain | Source (checked 2026-11-26) |
|---|---|---|
| 20 tiny kernels, V100 | 3.8 -> 3.4 us per kernel (~11%) | [NVIDIA 2019](https://developer.nvidia.com/blog/cuda-graphs/) |
| llama.cpp, Llama 7B, H100, batch 1 | up to 1.2x; less on bigger models and slower GPUs | [NVIDIA 2024](https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs/) |
| vLLM full vs piecewise, Qwen2.5-7B GPTQ, A100 40G | FA2: +5% throughput, TPOT 17.08 -> 16.57 ms; FlashInfer: +2%, TPOT 16.85 -> 16.34 ms | [vLLM PR #20059](https://github.com/vllm-project/vllm/pull/20059) |
| vLLM FULL_AND_PIECEWISE vs piecewise, Triton attention, small LLMs | ITL -38% (claim in PR text) | same |
| SGLang prefill, gpt-oss-120b, TP4, GB300 | full 1.93x, breakable 1.70x, torch.compile piecewise 1.45x vs eager | [LMSYS 2026](https://www.lmsys.org/blog/2026-08-17-advanced-cuda-graph) |
| SGLang memory | 42 shapes x 78-layer MoE add 2.4 GB of graph memory, but capture removes the eager activation peak, so total ended 0.5-1.1 GB *below* no-graph | same |
| PyGraph on 25 PyTorch workloads | "more than doubles the benefit" of graphs vs PyTorch 2 | [arXiv 2503.19779](https://arxiv.org/abs/2503.19779) |

Note the first vLLM row compares two graph modes, not graphs vs eager. I found no official vLLM
"graphs vs eager" number today; community runs report 2x+ at batch 1 on tiny models (unverified).

**When it does NOT help:**

- **Big models or big batches.** Each kernel is long; launch gaps are a tiny fraction.
- **Slow GPU, fast CPU** (e.g. T4 with a C++ engine): GPU is the bottleneck already (section 3.4).
- **Prefill of long prompts.** Compute-bound; a few us per kernel is noise. (SGLang's prefill gains
  above come from a Python engine with many small ops and tensor parallelism.)
- **Shapes that change every step** without buckets: you re-capture each time, which costs far more
  (hundreds of us) than you save.
- **CPU-side bottlenecks outside the graph**: scheduling, host sampling, detokenizing. Graphs do not
  touch them; overlap scheduling does ([continuous-batching](continuous-batching.md)).

## 8. Pitfalls and common bugs

| Pitfall | What you see | Fix |
|---|---|---|
| Kernel reads a scalar length passed by value | Correct for the captured step, wrong after | Read lengths from a device buffer |
| Buffer freed or re-allocated after capture | Garbage or crash on replay (llama.cpp invalidates all graphs on pool flush) | Fixed arena; re-capture if the arena ever moves |
| CPU code inside capture region | Silently skipped on replay | Keep host logic outside; assert in debug builds |
| Sync / `cudaMalloc` / `cudaMemcpy` (sync) during capture | Capture fails, `cudaStreamEndCapture` returns an error | Async copies into pre-allocated buffers |
| cuBLAS picks a different algorithm per shape or allocates workspace | Capture error or slower replay | Set workspace up front; capture after warm-up |
| No warm-up before capture | Lazy init (cuBLAS handles, module loading) lands in the graph | Run each bucket eagerly once, then capture |
| Dummy (padding) rows write into real KV blocks | Corrupted cache for a real request | Point dummy rows at a reserved scratch block |
| Attention plan computed on CPU per step (FlashInfer-style) baked into graph | Wrong split counts on longer sequences | Plan into device buffers before replay, or capture attention eagerly (piecewise) |
| Grid sized from max sequence length at capture | Too few blocks later | Grid from batch size; loop inside the kernel over length |
| Random sampling seeds frozen | Same "random" token every replay | Keep RNG state/offset in device memory (PyTorch's graph-safe RNG) |
| Too many buckets | Long start-up, extra memory | Coarse buckets; measure padding waste |
| Graph memory not counted in KV sizing | OOM after KV pool is sized | Capture **before** sizing the KV pool, then measure free memory |
| HIP graph feature gaps | Capture errors only on AMD | `--no-graphs` switch; per-backend capability flag |
| Debugging inside a graph | Profiler shows one big blob | Debug flag that runs the same runner path eagerly (SGLang `--debug-cuda-graph`) |

## 9. How ULIE should do it

### 9.1 Fit with decisions already made

- **Fixed addresses are already promised.** Architecture 4.4: one KV allocation + workspace arena,
  no device malloc on the per-token path ([architecture](../../../design-history/architecture.md), [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md)).
- **Persistent batch.** The model runner keeps a fixed state row per request with inputs prepared on
  the device and no sync inside the loop ([architecture](../../../design-history/architecture.md) 4.3). These are
  exactly the graph-friendly buffers.
- **Backend abstraction** ([ADR-0005](../../../adr/0005-backend-abstraction.md)) owns `Stream`; graphs
  belong at the same layer, as an optional capability.
- **Equivalence tests** "graphs on vs off" are already in [ADR-0021](../../../adr/0021-testing-and-benchmarking-approach.md).
- **Planned for M4, epic E4.3** (decode graphs per bucket + fusions), measured under NFR-P19; graph
  capture time is part of cold start (NFR-P27).

### 9.2 Design sketch

```cpp
// backend layer (Layer 1): optional capability, CUDA and HIP share the code via a macro shim
struct GraphExec { virtual void launch(Stream&) = 0; virtual ~GraphExec() = default; };
class Device {
  virtual bool supports_graphs() const = 0;
  virtual std::unique_ptr<GraphExec> capture(Stream&, const std::function<void(Stream&)>& body) = 0;
};

// model runner
class DecodeGraphs {
  std::vector<int> buckets_ = {1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128};   // tune by measurement
  std::map<int, std::unique_ptr<GraphExec>> exec_;
public:
  void capture_all(ModelRunner& r, Stream& s);  // warm-up eager once per bucket, then capture
  bool run(ModelRunner& r, int batch, Stream& s) {
    auto it = std::lower_bound(buckets_.begin(), buckets_.end(), batch);
    if (it == buckets_.end()) return false;     // too big: caller runs eager
    r.pad_rows(batch, *it);                     // dummy rows -> scratch KV block, len 1
    exec_.at(*it)->launch(s);
    return true;
  }
};
```

Rules for the step:

1. Only **pure decode steps** (every request has 1 new token) use graphs in v1. Mixed or prefill steps
   run eager. This matches vLLM's `FULL_DECODE_ONLY` and keeps ULIE's own paged-decode attention
   simple: it reads `seq_lens` and the block table from device buffers.
2. Before replay: one async host-to-device copy of a packed input struct (token ids, positions,
   seq_lens, slot mapping, block-table rows) into fixed buffers. One copy, not five.
3. Sampling inside the graph when it is a GPU kernel; the token ids come back with one async copy.
4. Capture at start-up, **before** sizing the KV pool; report graph memory in `memory_stats()`.
5. Never capture during serving (LMDeploy's rule): no latency spikes.
6. Switch: `graphs: auto|on|off` in YAML (D18), `--no-graphs` flag; `auto` = on for CUDA, off for HIP
   until an MI300X milestone run passes the equivalence test.
7. FlashInfer fast path (if spike S1 passes): use its decode "plan" outside the graph writing into
   fixed buffers, or keep attention eager via a piecewise split. Decide after measuring.
8. Speculative decoding later: add buckets keyed by `batch x (k+1)` tokens (uniform batches), as
   vLLM's UNIFORM_BATCH level does.

### 9.3 Later (after v1)

- Piecewise graphs for prefill and mixed steps, split at attention by hand (no compiler).
- `cudaGraphExecUpdate` instead of one graph per bucket, if memory per graph becomes a problem.
- Conditional nodes for multi-step decode inside one graph: research only.

### 9.4 ADRs

No ADR covers graphs yet. Suggest **ADR-0023 "Decode GPU graphs per batch-size bucket"** when E4.3
starts, recording: decode-only in v1, bucket list, start-up capture, `auto` default per backend, and
the NFR-P19 measurement. Until then, this note and [architecture](../../../design-history/architecture.md) 4.3 hold the plan.

## 10. Hands-on exercises

1. **Launch overhead micro-benchmark (Kaggle T4, 30 min).** Launch an empty kernel 10,000 times:
   (a) with `cudaDeviceSynchronize` after each, (b) queued, (c) captured once into a graph of 400
   launches and replayed 25 times. Compare per-kernel time with section 2.1.

```cpp
// graphs.cu  -  nvcc -O2 -arch=sm_75 graphs.cu -o graphs && ./graphs
#include <cstdio>
#include <chrono>
__global__ void tiny(float* x) { if (threadIdx.x == 0) x[blockIdx.x] += 1.f; }
int main() {
  float* d; cudaMalloc(&d, 1024 * sizeof(float));
  cudaStream_t s; cudaStreamCreate(&s);
  auto t = [] { return std::chrono::high_resolution_clock::now(); };
  const int N = 400, R = 25;
  for (int i = 0; i < 100; ++i) tiny<<<1, 32, 0, s>>>(d);  // warm-up
  cudaStreamSynchronize(s);
  auto t0 = t();
  for (int r = 0; r < R; ++r) { for (int i = 0; i < N; ++i) tiny<<<1, 32, 0, s>>>(d); cudaStreamSynchronize(s); }
  auto t1 = t();
  cudaGraph_t g; cudaGraphExec_t ge;
  cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  for (int i = 0; i < N; ++i) tiny<<<1, 32, 0, s>>>(d);
  cudaStreamEndCapture(s, &g);
  cudaGraphInstantiate(&ge, g, 0);
  cudaGraphLaunch(ge, s); cudaStreamSynchronize(s);         // first launch is slower
  auto t2 = t();
  for (int r = 0; r < R; ++r) { cudaGraphLaunch(ge, s); cudaStreamSynchronize(s); }
  auto t3 = t();
  auto us = [](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
  printf("eager: %.2f us/kernel, graph: %.2f us/kernel\n", us(t0, t1) / (N * R), us(t2, t3) / (N * R));
}
```

2. **llama.cpp on and off (Kaggle T4).** Build with CUDA, then run `llama-bench -m qwen3-0.6b-q8_0.gguf
   -p 0 -n 128` twice, once with `GGML_CUDA_DISABLE_GRAPHS=1`. Compare tokens/s. Predict first, using
   section 3.4: expect a small gain on T4.
3. **See the gaps (Kaggle T4).** Profile exercise 2 with `nsys profile` and look at the gaps between
   kernels in the timeline, eager vs graph.
4. **Padding waste (laptop, Python).** Simulate 10,000 decode steps with batch sizes drawn from your
   continuous-batching simulator. For bucket lists `{powers of 2}` and vLLM's list, report average
   padded rows and the number of graphs. Pick ULIE's v1 list.
5. **Read code (1 h).** In llama.cpp, find `ggml_cuda_graph_update_required` and list what it compares
   to decide on re-capture. In LMDeploy, read `graph_runner/README.md` and write down when eager is chosen.

## 11. Quiz

1. Why does a 0.6B model gain more from graphs than a 70B model on the same GPU?
2. A kernel takes `int seq_len` as a launch argument. What goes wrong after capture, and how do you fix it?
3. Batch size 37 arrives and buckets are vLLM's default list. Which bucket is used and how many dummy rows?
4. Why must graphs be captured before the KV pool is sized?
5. What is a piecewise graph, and why are its pieces keyed by token count rather than batch size?
6. Give two cases where CUDA graphs give almost no gain.

<details>
<summary>Answers</summary>

1. Both launch about the same number of kernels per step, but the 0.6B kernels are much shorter, so
   fixed launch overhead is a larger share of step time (section 3.4).
2. The value is frozen at capture, so every replay uses the old length: wrong attention results.
   Read the length from a device buffer that is updated before each replay.
3. Bucket 40 (from `range(8, 256, 8)`); 3 dummy rows.
4. Graph instances and capture-time buffers take GPU memory. If the KV pool already took "all free
   memory", capture or a later step runs out of memory. Capture first, then measure free memory.
5. The forward pass is split at attention: graph pieces for everything else, attention eager in
   between. Non-attention ops only see a flat `[num_tokens, hidden]` tensor, so token count fully
   defines their shapes, which also lets prefill and mixed batches use them.
6. Any two of: large model or large batch (long kernels); slow GPU with a fast C++ host (T4);
   long-prompt prefill (compute-bound); shapes that change every step without buckets; bottleneck
   in CPU work outside the graph.
</details>

## 12. Sources

All checked 2026-11-26.

- CUDA Programming Guide, CUDA Graphs: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html
- NVIDIA blog, Getting started with CUDA graphs (A. Gray, 2019): https://developer.nvidia.com/blog/cuda-graphs/
- NVIDIA blog, Optimizing llama.cpp AI inference with CUDA graphs (2024): https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs/
- NVIDIA blog, Dynamic control flow in CUDA graphs with conditional nodes: https://developer.nvidia.com/blog/dynamic-control-flow-in-cuda-graphs-with-conditional-nodes
- ROCm HIP graphs guide: https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/hipgraph.html
- PyTorch CUDA semantics (CUDA Graphs section): https://docs.pytorch.org/docs/2.15/notes/cuda.html
- PyGraph, Ghosh et al., arXiv 2503.19779: https://arxiv.org/abs/2503.19779
- vLLM CUDA graphs design doc: https://docs.vllm.ai/en/latest/design/cuda_graphs.html
- vLLM CompilationConfig: https://docs.vllm.ai/api/vllm/config/compilation.html
- vLLM PR #20059 (full graphs separate from compilation): https://github.com/vllm-project/vllm/pull/20059
- SGLang / LMSYS, Advanced CUDA graph techniques (2026-08-17): https://www.lmsys.org/blog/2026-08-17-advanced-cuda-graph
- SGLang piecewise CUDA graph docs: https://docs.sglang.io/docs/advanced_features/piecewise_cuda_graph
- SGLang runner sources: https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/model_executor/runner
- TensorRT-LLM DecodeCudaGraphConfig: https://nvidia.github.io/TensorRT-LLM/latest/llm-api/reference/DecodeCudaGraphConfig.html
- TensorRT-LLM Torch Compile & Prefill CUDA Graph: https://nvidia.github.io/TensorRT-LLM/1.4.0rc1/features/torch_compile_and_piecewise_cuda_graph.html
- llama.cpp graph sources: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cuda/graph.cuh , https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cuda/ggml-cuda.cu
- llama.cpp release b8893 (HIP graphs default on, #22254): https://newreleases.io/project/github/ggml-org/llama.cpp/release/b8893
- LMDeploy graph runner README: https://raw.githubusercontent.com/InternLM/lmdeploy/main/lmdeploy/pytorch/backends/cuda/graph_runner/README.md
- Qwen3-0.6B config: https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json
- NVIDIA T4 datasheet (320 GB/s): https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf (checked 2026-11-24)
- ULIE: ../../../architecture.md, ../../domains/quantization-and-optimization.md, ../../../nfr.md, ../../../plan/milestones.md
