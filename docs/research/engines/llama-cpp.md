# Engine teardown: llama.cpp

**Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Study:** GGUF, CPU inference, low-bit quantization, hybrid CPU-GPU execution, backend portability (CUDA/HIP from one source, Metal, Vulkan, SYCL) · **Reference for:** Portable inference
Deeper source read: [../landscape/engines/llama-cpp.md](../landscape/engines/llama-cpp.md).

This note gives evidence and a recommendation on **R1, R2, R3, R4, R5 and R7** (see the
[README table](../README.md#decisions-to-re-examine)). Scope as given: [brief.md, section 3](../brief.md).

## Plain-English summary
- **llama.cpp is two layers.** `ggml` is a tensor library with pluggable hardware backends. `libllama`
  sits on top: model loading (GGUF), about 180 architectures, the KV cache, sampling. `llama-server` is
  an OpenAI-compatible HTTP server on top of `libllama`. All of it is C/C++ with an MIT licence. It
  reached **v1.0.0 on 13 Nov 2026**, with a promise of semantic versioning for the C APIs.
- **Its portability comes from one small interface.** Every backend (CPU, CUDA, HIP, Vulkan, SYCL,
  Metal, CANN, OpenCL, OpenVINO and more) fills in the same few C structs: device, buffer type,
  buffer, and "compute this graph". A scheduler splits each graph across devices and falls back to
  the CPU for ops a device cannot run. This is the best working example of the brief's "backend
  abstraction layer", and we should copy its shape.
- **AMD comes almost free from CUDA code.** The HIP backend has no kernels of its own. It compiles the
  CUDA files through a header that renames `cuda*` calls to `hip*`. But it still needs AMD-specific
  tuning files. This backs "CUDA first, written HIP-portable" (R4).
- **The breadth is a team effort.** ggml's source is about 515,000 lines. The CPU backend alone is
  about 97,000; CUDA about 53,000; Vulkan about 54,000; SYCL about 55,000. Many backends are written
  by the hardware vendors themselves. One developer cannot match this, so tiers (R5) are right.
- **GGUF + k-quants are why people use llama.cpp.** A Q4_K_M 8B model is about 4.6 GiB instead of
  15 GiB, so it fits a T4 or a 14 GB laptop. Supporting GGUF (R7) opens that whole ecosystem, but a
  "Q4_K_M" file actually mixes Q4_K, Q5_K and Q6_K tensors, so "support Q4_K" means three types.
- **The server is good for a few users, weak for many.** It has slots, continuous batching, a shared
  KV pool and prefix reuse. But one thread runs the whole loop, and published tests show its
  throughput flattening under load while vLLM keeps rising. A CUDA error aborts the process.
  That is the gap a "small vLLM" can fill, and it is a good portfolio story.
- **Reuse ggml as a whole? No for v1.** It would hand us 14 backends, but its graph model and op set
  would own our KV layout, kernels and scheduler, which is exactly the learning the project is about.
  **Reuse its ideas, its file format, its quant block layouts and its code as a reference (MIT);
  keep a "ggml backend adapter" as a later option.**

## Questions
- What are llama.cpp's parts, and how does a request flow through `llama-server`?
- How does ggml abstract hardware (CUDA, HIP, SYCL, Vulkan, Metal, CANN, OpenCL)? How are ops placed
  across devices, and how does CPU-GPU hybrid offload work?
- What is GGUF, what are k-quants and i-quants, and what would v1 need to read real GGUF files?
- How does its KV cache work (no PagedAttention?), and how do slots and continuous batching work?
- How does it perform under concurrency compared with vLLM?
- Could ggml be reused as our backend layer? What would we gain and lose?
- Licence and maintenance status; what this means for R1, R2, R3, R4, R5, R7.

## Sources
All checked 2026-11-24. Source code was read from a shallow clone of `master` at commit
[`51831d4`](https://github.com/ggml-org/llama.cpp/commit/51831d47d0a47b8a7d07c9ff262ebe4b0a211790)
(committed 2026-11-23), called "@51831d4" below. Line counts are my own `wc -l` of that tree.

| # | Source | Used for |
|---|---|---|
| S1 | [llama.cpp repo](https://github.com/ggml-org/llama.cpp) and [README @51831d4](https://github.com/ggml-org/llama.cpp/blob/51831d4/README.md) | Licence, stars, scope |
| S2 | [HF blog: llama.cpp v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) (13 Nov 2026) | Versioning promise, 150+ architectures, distribution |
| S3 | [docs/release.md](https://github.com/ggml-org/llama.cpp/blob/51831d4/docs/release.md), [releases page](https://github.com/ggml-org/llama.cpp/releases) | Release process, nightly `bNNNNN` builds, binary assets |
| S4 | [ggml-backend-impl.h](https://github.com/ggml-org/llama.cpp/blob/51831d4/ggml/src/ggml-backend-impl.h), [ggml-backend.h](https://github.com/ggml-org/llama.cpp/blob/51831d4/ggml/include/ggml-backend.h) | Backend interface, scheduler |
| S5 | [docs/ops.md](https://github.com/ggml-org/llama.cpp/blob/51831d4/docs/ops.md) | Op support per backend |
| S6 | [ggml-hip/CMakeLists.txt](https://github.com/ggml-org/llama.cpp/blob/51831d4/ggml/src/ggml-hip/CMakeLists.txt), [ggml-cuda/vendors/hip.h](https://github.com/ggml-org/llama.cpp/blob/51831d4/ggml/src/ggml-cuda/vendors/hip.h) | CUDA → HIP single source |
| S7 | [docs/build.md](https://github.com/ggml-org/llama.cpp/blob/51831d4/docs/build.md), [ggml-cuda/CMakeLists.txt](https://github.com/ggml-org/llama.cpp/blob/51831d4/ggml/src/ggml-cuda/CMakeLists.txt) | Build options, CUDA archs |
| S8 | [GGUF spec (ggml repo)](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [gguf.h](https://github.com/ggml-org/llama.cpp/blob/51831d4/ggml/include/gguf.h) | File format |
| S9 | [ggml.h `enum ggml_type`](https://github.com/ggml-org/llama.cpp/blob/51831d4/ggml/include/ggml.h), [ggml-common.h](https://github.com/ggml-org/llama.cpp/blob/51831d4/ggml/src/ggml-common.h) | Quant types and block layouts |
| S10 | [tools/quantize/README.md](https://github.com/ggml-org/llama.cpp/blob/51831d4/tools/quantize/README.md), [llama-quant.cpp](https://github.com/ggml-org/llama.cpp/blob/51831d4/src/llama-quant.cpp), [k-quants PR #1684](https://github.com/ggml-org/llama.cpp/pull/1684), [imatrix PR #4861](https://github.com/ggml-org/llama.cpp/pull/4861) | k-quants, sizes, mixes |
| S11 | [tools/server/README.md](https://github.com/ggml-org/llama.cpp/blob/51831d4/tools/server/README.md), [README-dev.md](https://github.com/ggml-org/llama.cpp/blob/51831d4/tools/server/README-dev.md) | Server design, flags |
| S12 | [llama-kv-cache.h](https://github.com/ggml-org/llama.cpp/blob/51831d4/src/llama-kv-cache.h), [llama-kv-cells.h](https://github.com/ggml-org/llama.cpp/blob/51831d4/src/llama-kv-cells.h) | KV cache design |
| S13 | [docs/multi-gpu.md](https://github.com/ggml-org/llama.cpp/blob/51831d4/docs/multi-gpu.md), [docs/moe-cache.md](https://github.com/ggml-org/llama.cpp/blob/51831d4/docs/moe-cache.md), [common/arg.cpp](https://github.com/ggml-org/llama.cpp/blob/51831d4/common/arg.cpp) | Offload, split modes |
| S14 | [docs/backend/OPENVINO.md](https://github.com/ggml-org/llama.cpp/blob/51831d4/docs/backend/OPENVINO.md) and other `docs/backend/*.md` | Vendor backends |
| S15 | [Red Hat: vLLM or llama.cpp (30 Sep 2025)](https://developers.redhat.com/articles/2025/09/30/vllm-or-llamacpp-choosing-right-llm-inference-engine-your-use-case) | Concurrency benchmark |
| S16 | [Vulkan scoreboard, discussion #10879](https://github.com/ggml-org/llama.cpp/discussions/10879) | Vulkan vs CUDA/ROCm (community numbers) |
| S17 | [ggml repo](https://github.com/ggml-org/ggml) | ggml as a standalone library |
| S18 | [Simon Willison: ggml.ai joins Hugging Face (20 Feb 2026)](https://simonwillison.net/2026/Feb/20/ggmlai-joins-hugging-face/), [discussion #19759](https://github.com/ggml-org/llama.cpp/discussions/19759) | Governance and funding |
| S19 | [mlc-ai/tokenizers-cpp](https://github.com/mlc-ai/tokenizers-cpp) | C++ wrapper for HF tokenizers (R3) |

## Findings

### Facts
| Item | Value | Source |
|---|---|---|
| Licence | MIT for llama.cpp and ggml ("Copyright (c) 2023-2026 The ggml authors"). Vendored: cpp-httplib (MIT), nlohmann/json (MIT), stb, miniaudio, subprocess.h (public domain) | S1 (checked 2026-11-24) |
| Popularity | about 136k stars, 26k forks, 12,672 commits on master; ggml repo about 16k stars | S1, S17 (checked 2026-11-24) |
| Versions | libllama **1.0.0** and libggml **1.0.0** (root and ggml `CMakeLists.txt` @51831d4); v1.0.0 announced 13 Nov 2026. Nightly builds tagged `bNNNNN`; latest seen **b12651** (23 Nov 2026). Release tags are git tags only, not GitHub Release objects | S2, S3 (checked 2026-11-24) |
| Versioning promise | "both llama.cpp and ggml will reflect API and ABI incompatibilities with major-version bumps" | S2 (checked 2026-11-24) |
| Governance | ggml.ai team (Georgi Gerganov) joined Hugging Face on 20 Feb 2026; projects stay open source and community-run | S18 (checked 2026-11-24; read via secondary coverage, primary discussion text not read) |
| Size @51831d4 | `ggml/src` ≈ 515k lines; CPU ≈ 97k; CUDA ≈ 53k; Vulkan ≈ 54k; SYCL ≈ 55k; Metal ≈ 36k; OpenVINO ≈ 27k; `src/` (libllama) ≈ 125k; `tools/server` ≈ 31k; `common` ≈ 48k | own count |
| Architectures | 182 `LLM_ARCH_*` entries in `llama-arch.h`; blog says "more than 150 architecture variants" | S2, own count |
| Backends in tree | CPU, BLAS, CUDA, HIP, MUSA, Vulkan, SYCL, Metal, OpenCL, CANN, OpenVINO, WebGPU, Hexagon (Qualcomm NPU), ZenDNN, zDNN (IBM Z), RPC, VirtGPU, ET | `ggml/src/` listing @51831d4 |
| Prebuilt binaries (b12651) | Linux: CPU x64/arm64, Vulkan, CUDA 12.8 and 13.5, ROCm 10.0, OpenVINO, SYCL. Windows: CPU, CUDA 12.4 and 13.5, Vulkan, OpenCL (Adreno), OpenVINO, SYCL, ROCm 10.0. macOS arm64/x64, iOS, Android, Snapdragon | S3 (checked 2026-11-24); ROCm "10.0.0" confirmed in `.github/workflows/release.yml` @51831d4 |
| T4 support | Default CUDA archs include `75-virtual`; FlashAttention and quantized matmul (MMQ) have Turing tensor-core paths (`turing_mma_available`) | S7, `fattn.cu`, `mmq.cu` @51831d4 |

### Architecture
```
llama-server (C++, cpp-httplib)      llama-cli / llama-bench / llama-quantize ...
  HTTP threads: parse JSON, chat template (own Jinja), tokenize
  server_queue ──► server_context (ONE thread): slots, update_slots(), sampling
        │
libllama (src/): GGUF loader (mmap) · arch registry (182 archs) · graph builders
                 KV cache / recurrent / hybrid memory · vocab (9 tokenizer types) · sampler · grammar
        │  builds a ggml_cgraph per micro-batch
ggml: tensors + ops (≈120 ops) · ggml-alloc · ggml_backend_sched (splits graph across devices)
        │
backends: CPU (SIMD, AMX, KleidiAI, llamafile sgemm) · CUDA (+HIP, MUSA via headers) · Vulkan
          SYCL · Metal · OpenCL · CANN · OpenVINO · WebGPU · Hexagon · BLAS · RPC ...
```

**How a request flows (S11, README-dev).** An HTTP worker thread parses the JSON, applies the chat
template, tokenizes and pushes a `server_task` onto `server_queue`. The single `server_context`
thread moves the task into a free **slot** (`server_slot`, one llama "sequence"). Each loop,
`update_slots()` fills **one shared batch**: one new token for each generating slot, plus prompt
tokens for slots still in prefill, until the batch is full. Then one `llama_decode` runs the batch,
and the loop samples a token per slot and pushes results to `server_response`. HTTP threads turn
results into JSON/SSE. Slots with different LoRA adapters cannot share a batch.

**The backend interface (S4).** Four C vtables, versioned by `GGML_BACKEND_API_VERSION 3`:

| Struct | Main functions | What it means |
|---|---|---|
| `ggml_backend_reg_i` | `get_device_count`, `get_device`, `get_proc_address` | One per backend library; can be a `.so`/`.dll` loaded at run time (`GGML_BACKEND_DL`) |
| `ggml_backend_device_i` | `get_memory`, `get_type`, `get_props`, `init_backend`, `get_buffer_type`, `supports_op`, `supports_buft`, `offload_op`, events | Discovery, memory query, capability check per op |
| `ggml_backend_buffer_type_i` / `buffer_i` | `alloc_buffer`, `get_alignment`, `get_max_size`, `is_host`, `set_tensor`, `get_tensor`, `cpy_tensor` | Memory on a device, host-pinned or not |
| `ggml_backend_i` | `graph_compute`, async get/set/copy, `synchronize`, `event_record/wait`, `graph_optimize` | Run a whole graph (async where possible) |

Compared with the brief's `ExecutionBackend` sketch (initialize, load_model, allocate_memory,
execute, synchronize, release), ggml has no `load_model`: models are just tensors in buffers.
It adds two things the sketch lacks: **`supports_op` per op and dtype**, and a separate
**buffer type** (so "pinned host memory for device X" is a first-class idea).

**Scheduler and hybrid offload (S4, S13).** `ggml_backend_sched` takes a list of backends in
priority order. It assigns each graph node to a backend, preferring the device that holds the
node's weights and that `supports_op`, inserts copies between devices, and allocates compute
buffers. Hybrid CPU-GPU execution falls out of this:
- `-ngl N` keeps N layers' weights in VRAM; the rest stay in (mmap'd) host RAM and run on the CPU.
- `-ot <regex>=<buffer type>` places any tensor anywhere; `--cpu-moe` / `--n-cpu-moe N` keep MoE
  expert weights on the CPU (the common trick for big MoE models on small GPUs).
- `offload_op`: for big batches (≥ 32 tokens by default, `GGML_OP_OFFLOAD_MIN_BATCH`), the CUDA
  backend pulls host-resident weights over PCIe and runs the op on the GPU, because prefill is
  compute-bound. Decode (small batches) runs host weights on the CPU.
- A new **MoE cache** keeps the most-used experts in VRAM for small batches (S13).
- `--fit on` (default) auto-sizes unset options to device memory.
- Multi-GPU: `--split-mode layer` (default, pipeline-style) or `tensor` (experimental tensor
  parallel, NCCL optional, "no guarantees" outside CUDA) (S13).

**Single-source CUDA/HIP (S6).** `ggml-hip/CMakeLists.txt` globs `../ggml-cuda/*.cu`. The header
`ggml-cuda/vendors/hip.h` maps CUDA names to HIP ones; `musa.h` does the same for Moore Threads.
AMD still needs its own tuning: separate MMQ config headers exist for CDNA, GCN, RDNA2, RDNA3,
RDNA3.5 and RDNA4, and there is a `hip-quality-check` CI workflow.

**KV cache (S12).** Not PagedAttention-style blocks. Per layer, one K and one V tensor hold a pool
of **cells** (one cell = one token position). Each cell records its position and a
`std::bitset<256>` of the sequences that use it (`LLAMA_MAX_SEQ = 256`), so sequences can share
prefix cells. `find_slot` finds cells for each micro-batch (contiguous or not). Attention reads
the cache through a mask; a newer op, `ggml_flash_attn_ext_rows`, lets each sequence attend only
to its own list of cell rows (implemented on CPU, CUDA, Vulkan @51831d4). In effect this is
paging with a page size of one token. With `--kv-unified` (default when slot count is auto) all
slots share one pool; otherwise each slot gets `n_ctx / n_parallel`. Other memory types exist for
SWA (`iswa`), recurrent (Mamba/RWKV) and hybrid models, and for DeepSeek's sparse attention.
KV can be stored as f16, bf16, q8_0, q4_0 and others (`-ctk`, `-ctv`).

**Prompt reuse in the server.** A new request goes to the slot whose cached prompt is most similar
(`--slot-prompt-similarity`, default 0.10). `--cache-ram` (default 8192 MiB) keeps old prompt
caches in host RAM; `--cache-reuse` shifts matching chunks; context checkpoints (default 32 per
slot) help SWA and recurrent models; `--slot-save-path` saves a slot's KV to disk (S11).

**Serving features (S11).** OpenAI- and Anthropic-compatible endpoints, tool calling, JSON schema
and GBNF grammars, multimodal, embeddings/reranking, speculative decoding, Prometheus `/metrics`
(off by default), API keys, a **router mode** that runs each model in a **child process** and
restarts it, sleep on idle, and resumable SSE streams. The built-in Jinja engine lives in
`common/jinja/`.

**GGUF and quant types (S8, S9, S10).** GGUF v3 is one file: header, key-value metadata
(architecture, hyper-parameters, tokenizer, chat template), tensor infos, then aligned tensor data
(default 32 bytes, `general.alignment`). llama.cpp loads **only GGUF**: safetensors is converted
offline by `convert_hf_to_gguf.py` (Python). Types in `enum ggml_type` @51831d4 include F32, F16,
BF16, F8_E4M3, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, the k-quants Q2_K–Q8_K, i-quants IQ1_S–IQ4_XS, ternary
TQ1_0/TQ2_0, MXFP4 and NVFP4.

| Type | Block | Bits/weight (from code comments) | Note |
|---|---|---|---|
| Q8_0 | 32 weights, one f16 scale | 8.5 | Simplest; good first type |
| Q4_0 | 32 weights, one f16 scale | 4.5 | Legacy, fast, lower quality |
| Q4_K | 256-weight super-block of 8 sub-blocks; 6-bit sub-scales and mins; f16 super-scale | 4.5 | Core of Q4_K_M |
| Q5_K | same layout + 1 high bit | 5.5 | Used inside Q4_K_M |
| Q6_K | 256 super-block, 16 sub-blocks, 8-bit scales | 6.5625 | `output`, some `attn_v`/`ffn_down` in Q4_K_M |
| IQ* | lattice / codebook ("importance") quants | 1.6–4.5 | Need an importance matrix to be good |

**A "Q4_K_M" file is a mix.** `llama-quant.cpp` raises some `attn_v` and `ffn_down` tensors to
Q6_K or Q5_K, and other rules use Q5_K. So reading popular Q4_K_M files needs Q4_K **and** Q5_K
**and** Q6_K kernels (plus F32 norms). Measured effect (quantize README, Llama-3.1-8B, hardware
not stated): F16 = 14.96 GiB, Q8_0 = 7.95 GiB, **Q4_K_M = 4.58 GiB (4.89 bpw)**, Q2_K = 2.95 GiB.
Text generation on that (unnamed) machine went from 29 t/s at F16 to 72 t/s at Q4_K_M, which
shows that decode is memory-bound.

**CPU backend (S7).** Hand-written SIMD per architecture (`arch/x86, arm, riscv, powerpc, s390,
loongarch, wasm`), Intel AMX, Arm KleidiAI, llamafile's tinyBLAS sgemm, online weight
"repacking" into interleaved layouts, and `GGML_CPU_ALL_VARIANTS` to build every ISA variant
and pick one at run time.

### What it does well / its limits
| Does well | Limits (for our goals) |
|---|---|
| Widest hardware reach of any engine (goal 1), one interface | Op coverage is uneven: e.g. `FLASH_ATTN_EXT` is only "partial" on CUDA, Metal, Vulkan, SYCL and others in `ops.md`; OpenVINO is marked "work in progress" (S5, S14) |
| Runs on CPU, laptops, T4s, Macs; GGUF + k-quants fit big models into small memory | Built for one or few users. Red Hat (H200, Llama-3.1-8B, llama.cpp b6100 vs vLLM 0.10.0): llama.cpp throughput "remains almost perfectly flat" with load; vLLM reached >35× its requests/s at 64 users. Caveat: the article does not show the `-np` slot setting, which may have limited llama.cpp (S15) |
| Hybrid offload is flexible and well tuned (`-ngl`, `-ot`, MoE cache) | One thread runs all slots; post-processing on it hurts throughput (README-dev) |
| Model breadth (182 archs), fast new-model support | No continuous-batching scheduler with token budgets, priorities or preemption like vLLM; KV pool is fixed at start; `-np` divides context per slot when not unified |
| Mature C++ server: OpenAI API, tools, grammars, router with child processes | A CUDA error calls `GGML_ABORT` and kills the process (`ggml_cuda_error` in `ggml-cuda.cu`); ~830 `GGML_ABORT/ASSERT` in CUDA `.cu` files. Isolation only through router mode |
| MIT licence; single binary; installers for every OS | Custom ops (`GGML_OP_CUSTOM`) run only on CPU; a new op must be added to every backend |
| Single-source CUDA/HIP, run-time loadable backends | Vulkan is portable but usually slower than CUDA on NVIDIA (community scoreboard, e.g. RTX 3080: CUDA ~2.6× pp512, ~2.1× tg128; mixed vs ROCm on AMD; numbers vary by date and driver; unverified for current builds) (S16) |

### Hands-on
Not run yet. This machine has no C++ compiler or CMake installed, and no GPU. Planned (using the
[benchmark protocol](../../design-history/benchmarking.md)) on a Kaggle/Colab T4:
1. Prebuilt CUDA binary or `cmake -B build -DGGML_CUDA=ON && cmake --build build -j`.
2. `llama-bench -m Qwen3-0.6B-Q8_0.gguf -ngl 99 -p 512 -n 128` and the same with Q4_K_M and F16.
3. `llama-server -m ... -np 8 --metrics`, then `vllm bench serve` style load at 1/8/32 users.
4. Same on CPU (`-ngl 0`) on the local development CPU, for the CPU baseline we must beat or match.
These numbers become the llama.cpp row of our benchmark table (R13).

## Options

### Option A: Use llama.cpp/ggml as the engine (wrap `libllama`)
Build only the serving layer on top of `libllama`. Fastest path to a working server with every
backend. But the KV cache, batching and kernels (the core of the brief and the job goal) would be
someone else's. It would be "another llama.cpp front end" (Ollama, LM Studio already exist).
Effort low, performance as llama.cpp, portability excellent, **learning value low**.

### Option B: Reuse ggml as our backend layer (our scheduler and KV manager, ggml for execution)
Our engine builds ggml graphs and runs them through `ggml_backend_sched`.
- Gains: CPU, CUDA, HIP, Vulkan, SYCL, Metal, OpenVINO at once; quant kernels for all GGUF types.
- Costs: our paged KV design must fit ggml ops (the new `flash_attn_ext_rows` helps, but only on
  some backends). Custom kernels must be added inside ggml for each backend, or run CPU-only. We
  inherit `GGML_ABORT` on device errors. Our own CUDA kernels would compete with ggml's instead of
  being the product. Tracking a fast-moving, ~515k-line dependency.
Effort medium, performance good on CPU and fair on GPU for batched serving (unmeasured), portability
excellent, learning value medium (scheduler and KV yes, kernels and backends no).

### Option C: Build our own engine, copy ggml's *design*, reuse its *format and code as reference*
Own backend interface modelled on ggml's four structs (device, buffer type, buffer, compute) plus
`supports_op` and a fallback scheduler. Own CUDA kernels written HIP-portable through a vendor
header like `vendors/hip.h`. Read GGUF ourselves; implement Q8_0, Q4_K, Q5_K, Q6_K dequant and
GEMV, checking bit-exactness against ggml's reference code. Use llama.cpp as the baseline to beat.
Effort high, performance depends on us, portability limited to tiers, **learning value high**.

### Option D: C + a later "ggml adapter" backend
Option C for v1, plus (later, optional) one backend in our interface that hands a whole layer or
whole model graph to ggml. This could reach Vulkan, SYCL and Metal without writing those
backends. Unknown: whether a clean layer-level boundary exists without copying KV data. Effort for
the adapter medium; feasibility **unverified**, needs a spike.

### What each R item looks like through this teardown
| R | Evidence from llama.cpp | Points to |
|---|---|---|
| R1 | Everything, including a full OpenAI-compatible server with tools, Jinja and multimodal, is C++ in one binary; Python only for conversion scripts. Weak spots are design (one loop thread), not language | All-C++ engine **and** server is proven feasible; Python for tools only |
| R2 | ggml writes almost all its own kernels (quant matmul, FlashAttention incl. Turing) and still calls cuBLAS for float GEMM; but this took a large community. Its Turing paths prove T4 kernels are possible | Hybrid: vendor BLAS + own LLM kernels for selected ops; use ggml-cuda as an MIT reference |
| R3 | llama.cpp wrote its own tokenizer: `llama-vocab.cpp` 4,854 lines + `unicode.cpp` 1,685 + data tables; 9 tokenizer types and 68 pre-tokenizer enum values, tested by a CI job for pre-tokenizer hashes | A complete own tokenizer is a large, ongoing job; reuse |
| R4 | HIP build reuses all CUDA sources through a header; AMD tuning files per architecture | CUDA first, HIP-portable from day one |
| R5 | 18 backends, many written by vendors (Intel SYCL/OpenVINO, Huawei CANN, Qualcomm Hexagon/OpenCL, AMD ZenDNN, IBM zDNN); uneven op coverage even so | Tiers; an open backend interface; don't promise the full list |
| R7 | GGUF-only engine; safetensors via offline converter. Huge GGUF ecosystem; Q4_K_M = mixed types | Safetensors first, GGUF in v1 with K-quant set |

## Recommendation

**Overall: Option C now, with Option D as a later spike. Do not wrap libllama (A), and do not make
ggml our execution layer in v1 (B).** Confidence: **medium-high.** Why: Option B would give the
widest reach soonest, and that is a real advantage for goal (1). But it would make ggml own the
KV layout, the kernels and the backends, which are the parts that show inference-engineering depth.
The llama.cpp server's measured weakness (concurrency) is exactly what our own scheduler and
paged KV cache target, so building those is both the learning goal and a clear product reason.
The best of llama.cpp to take is its **design, file format, quant layouts and MIT code as a
reference**, plus its role as the **CPU/portable baseline** in benchmarks.

### Decisions
| # | Recommendation | Confidence |
|---|---|---|
| R1 | **Keep the earlier decision (D6): C++ from the HTTP socket down, one binary, no Python at run time; Python for tools, tests, converters.** llama-server shows a C++ OpenAI-compatible server with tools, Jinja and multimodal is workable for a small team. Its weaknesses (one loop thread, thread-per-request HTTP) are design choices we can avoid, not language limits. Add a C API so Python bindings stay possible (brief's "Python SDK"). The brief's "Python API server first" is not wrong, but this teardown gives no reason that outweighs one-binary deployment. | Medium-high (this teardown); final call together with domains 1, 9, 10 |
| R2 | **Hybrid: vendor BLAS for float GEMM (as ggml does with cuBLAS), own kernels for a chosen set (RMSNorm, RoPE, quant dequant+GEMV for Q8_0/Q4_K/Q5_K/Q6_K, paged decode attention, sampling), mature libraries for the fastest paths where they exist.** Use ggml-cuda's MIT kernels as a readable reference and a correctness oracle, not as a dependency. ggml shows kernels for T4 are possible, but also how big a full kernel set is (53k lines for CUDA alone). | Medium |
| R3 | **Reuse a mature tokenizer behind our own interface. Do not write a full tokenizer.** Two good candidates: HF `tokenizers` through [tokenizers-cpp](https://github.com/mlc-ai/tokenizers-cpp) (Apache-2.0; needs a Rust toolchain at build time; S19), or llama.cpp's `llama_vocab` (MIT, C++ only, loads from GGUF with `vocab_only`). Prefer HF tokenizers for safetensors models (it is the reference). Consider llama.cpp's for GGUF-only builds if the Rust build becomes a problem on Windows/ARM. A small own GPT-2 BPE stays as a learning exercise, tested against the library. | Medium-high |
| R4 | **CUDA first, written HIP-portable from the first kernel through a single vendor header (copy the `vendors/hip.h` pattern), HIP compile in CI early, AMD validation on rented GPUs later.** llama.cpp is the strongest evidence that one source serves both vendors, and also that AMD still needs per-architecture tuning, so "AMD from the start" at full quality is not realistic for one developer. | High |
| R5 | **Tiers: Tier 1 CPU (x86 AVX2 + ARM NEON) and NVIDIA CUDA sm_75+; Tier 2 AMD via HIP; Later: Metal, Vulkan, Intel (SYCL/OpenVINO), NPUs.** llama.cpp reaches 18 backends only with vendor-written code, and op coverage is still uneven. Copy ggml's interface shape (device / buffer type / buffer / compute, `supports_op`, run-time loadable backends, CPU fallback) so later backends are additive. The brief's full list is a target for the interface, not for v1. | High |
| R7 | **Safetensors first (v0.1); GGUF in v1.0 for the CPU path first, then CUDA.** Minimum useful type set: F32, F16, BF16, Q8_0, **Q4_K + Q5_K + Q6_K** (needed together for Q4_K_M files). Leave i-quants, MXFP4/NVFP4 and ternary types for later. Reading GGUF is cheap; kernels per type are the cost. Treat the GGUF parser as hostile-input code (fuzzed, size caps). | Medium-high |

### Reuse / abstract / build
| Component | Approach | Why |
|---|---|---|
| Backend interface (device, buffer type, buffer, compute, `supports_op`) | **Abstract** (own, modelled on ggml) | Proven shape for 18 backends; ours must fit our KV and scheduler |
| Graph scheduler across devices / CPU fallback | **Build** (simple version) | ggml's `sched` is the model; a per-layer placement is enough for v1 |
| Hybrid CPU-GPU offload (`-ngl`, tensor overrides) | **Defer** (design the seam now) | Valuable for T4/laptops; v1 is "all on one device" with clear errors |
| CPU kernels (SIMD GEMV/GEMM, quant dot products) | **Build** reference kernels; **reuse** ggml-cpu code/ideas as reference (MIT) | Learning value; ggml's are the bar to compare against |
| CUDA kernels (dequant, GEMV, attention) | **Build** selected ones; **reuse** cuBLAS for float GEMM | Matches R2; ggml-cuda as oracle |
| HIP port | **Reuse** the pattern (vendor header), **build** our header | Low cost, proven |
| Vulkan / SYCL / Metal / OpenVINO / CANN / OpenCL backends | **Defer** (or later ggml adapter, Option D) | Vendor-scale work |
| GGUF reader | **Build** (small, fuzzed) | Spec is simple; we need our own validation |
| GGUF writer / quantizer (`llama-quantize`, imatrix) | **Reuse** the llama.cpp tools offline | No reason to rebuild; files come from the Hub anyway |
| Quant block layouts (Q8_0, Q4_K, Q5_K, Q6_K) | **Reuse** the definitions exactly (bit-compatible) | Required to read GGUF files |
| Tokenizer | **Reuse** (HF tokenizers via C++ wrapper; llama.cpp vocab as fallback) | R3 |
| Chat templates (Jinja) | **Reuse** (llama.cpp `common/jinja` or minja, after review) | Matches security note; MIT |
| KV cache manager | **Build** (paged blocks, ref counts, prefix hashing) | Core learning; llama.cpp's cell pool is a useful contrast, not the plan |
| Scheduler / continuous batching | **Build** | llama.cpp's single loop is the weakness we target |
| HTTP server | **Reuse** cpp-httplib (as llama-server) behind an interface | Proven in llama-server; swap later if needed |
| Multi-GPU split modes | **Defer** | Domain 8 seams cover it |
| llama.cpp itself | **Reuse** as benchmark baseline (R13) and correctness reference | Same GGUF files make comparisons fair |

## Impact on the PRD
**Add**
- A backend interface requirement modelled on ggml: device discovery with free/total memory,
  buffer types (device, host-pinned), `supports_op(op, dtype)` checked at load time, clear error
  or CPU fallback when unsupported, and run-time loadable backend libraries (later).
- GGUF type set for v1.0: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K; a test that loads a real
  Q4_K_M file and matches llama.cpp's logits within a tolerance.
- llama.cpp (pinned build number) as the CPU and single-user baseline in every benchmark table,
  with the same GGUF file, context and load; record the `-np` and `--kv-unified` settings.
- A reliability requirement that device errors must not silently kill the server: either error
  paths that fail the request, or worker-process isolation (llama.cpp aborts; its router mode uses
  child processes). Feeds R9.
- A "reference oracle" test tier: our dequant/GEMV kernels must be bit-exact (or within stated
  tolerance) with ggml's reference implementations.

**Change**
- R7: GGUF moves from "out of scope for v1" to "v1.0, CPU first", after safetensors.
- R2/D7 wording: "own kernels for selected ops, vendor BLAS for GEMM, mature libraries where they
  clearly win" instead of "own kernels for everything LLM-specific".
- R5/platform tiers as above; Intel CPUs and AMD CPUs are covered by the CPU backend.

**Drop / keep out**
- Wrapping `libllama` as the engine (Option A).
- Writing a full tokenizer for every model family.
- Own quantizer and imatrix tooling (use llama.cpp's offline).

**Risks**
- GGUF kernel cost is under-estimated: three K-quant types plus their GPU versions.
- ggml APIs change fast; even with v1.0 semver, any code we copy must be pinned and credited (MIT
  notice in our licence files and SBOM).
- Our server may not beat llama.cpp at 1 user on CPU or on a T4; the portfolio story must be about
  concurrency and memory efficiency, measured honestly.
- The Red Hat comparison may understate llama.cpp (slot setting not shown); our own runs must use
  tuned llama.cpp settings, or the comparison will be unfair.

**Open questions**
- Option D: can a ggml adapter run at layer granularity with our paged KV, without copies? (spike)
- How fast is `flash_attn_ext_rows` (token-granular paging) compared with block paging? Worth a
  benchmark; it could change how big our KV blocks should be.
- HF tokenizers' Rust build on Windows ARM and in air-gapped builds; is llama.cpp's vocab a
  better default for GGUF?
- Exact Kaggle/Colab T4 llama.cpp numbers (hands-on step above).

**Unverified in this note**
- Governance details of the Hugging Face move (read via secondary coverage only).
- Vulkan vs CUDA ratios (community numbers, older builds).
- Hardware behind the quantize README's speed table.
- The full feasibility of Option D.
