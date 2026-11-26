# Engine deep dive: Mozilla llamafile

**Status:** researched 2026-11-26 (draft, awaiting owner review) · **Related:** the llama.cpp
teardown [llama-cpp.md](llama-cpp.md), because llamafile is llama.cpp repackaged. Source code was
read from a shallow clone of `main` at commit
[`334e664`](https://github.com/mozilla-ai/llamafile/commit/334e66444a96d5429fd2d667301bd067029b1eb5)
(committed 2026-11-05), called "@334e664" below. "Own reading" means I read the code myself and
nobody else has confirmed it. "Vendor claim" means the number comes from the makers.

## 1. Plain-English summary
- **What it is.** A way to ship an LLM as **one file** that runs on Linux, Windows, macOS and the
  BSDs, on x86-64 and ARM64, with no install. You download it, mark it executable, run it.
- **How.** It glues together three things: **llama.cpp** (the inference engine), **Cosmopolitan
  libc** (a C library that makes one binary run on six operating systems), and a **ZIP archive**
  appended to the binary that holds the GGUF weights and default arguments.
- **What it adds on top of llama.cpp.**
  - The single-file "Actually Portable Executable" (APE) packaging.
  - **tinyBLAS**: hand-written CPU matrix-multiply kernels, picked at run time for the CPU
    you have. Most of these were upstreamed into llama.cpp in 2024.
  - GPU support loaded at run time from prebuilt libraries, so one file can still use CUDA,
    ROCm, Vulkan or Metal.
  - A terminal chat UI and a syscall sandbox (pledge/SECCOMP, Landlock).
- **What it does not add.** No new scheduler, KV cache or batching. The server is llama.cpp's
  `llama-server` with patches. So its serving behaviour is llama.cpp's.
- **Status today.** Mozilla.ai took the project over in October 2025 and rebuilt it as the
  0.10 series, which tracks upstream llama.cpp through a patch set. Latest release: 0.10.6
  (15 Sep 2026).
- **For ULIE:** don't reuse the code. Copy three ideas: run-time CPU dispatch for one source,
  the register-blocked CPU GEMM as a learning reference, and a post-startup syscall sandbox.
  Do packaging and fallback differently.

**Everyday analogy.** A llamafile is a **self-heating ready meal**. The food (weights), the
recipe card (`.args`) and the heater (engine) are sealed in one tin. You don't need a kitchen or
pots; you pull the tab and eat. It is the same food a restaurant (llama.cpp) cooks; the clever
part is the tin. But you can't feed a hundred people from tins.

## 2. Facts
| Item | Value | Source |
|---|---|---|
| Maker | Started by Justine Tunney under Mozilla (Ocho / Builders) in Nov 2023; maintained by **Mozilla.ai** since Oct 2025 | [Mozilla Hacks intro](https://hacks.mozilla.org/2023/11/introducing-llamafile/), [Mozilla.ai "llamafile returns" (29 Oct 2025)](https://blog.mozilla.ai/llamafile-returns/) (checked 2026-11-26) |
| Licence | Apache-2.0 for llamafile's own code; its patches to llama.cpp and whisper.cpp are MIT, to stay upstreamable | [README](https://github.com/mozilla-ai/llamafile#licensing) (checked 2026-11-26) |
| Languages | C and C++ (built with `cosmocc`), CUDA C++ (`tinyblas.cu`), shell/Make build (`BUILD.mk`, no CMake), plus upstream llama.cpp sources as a git submodule | repo tree @334e664 |
| Latest version | **0.10.6**, 15 Sep 2026 (bundles llama.cpp b10441). `main` already says **0.10.7** in `llamafile/version.h` (unreleased) | [releases](https://github.com/mozilla-ai/llamafile/releases), tag date via `git fetch` (checked 2026-11-26) |
| Release cadence | 0.10.2 (29 May), 0.10.3 (2 Jun), 0.10.4 (16 Jul), 0.10.5 (3 Aug), 0.10.6 (15 Sep 2026): roughly monthly | [releases](https://github.com/mozilla-ai/llamafile/releases) (checked 2026-11-26) |
| Activity | 26.7k stars, 1.7k forks, 880 commits on `main`, 190 open issues, 19 open PRs; last commit 5 Nov 2026 | [repo](https://github.com/mozilla-ai/llamafile) (checked 2026-11-26) |
| Release files (0.10.6) | `llamafile` 351 MB (with CUDA + Vulkan libs), `llamafile-thin` 41.8 MB (no GPU libs), `whisperfile`, `transcribefile`, `diffusionfile`, `zipalign` | [0.10.6 assets](https://github.com/mozilla-ai/llamafile/releases/tag/0.10.6) (checked 2026-11-26) |
| Main use | Local, offline, single-user LLM use and distribution of a model as one file; desktop and edge | [README](https://github.com/mozilla-ai/llamafile) (checked 2026-11-26) |
| Pinned upstream | llama.cpp submodule at `8642541`, whisper.cpp at `2eeeba5` | `git ls-tree HEAD` @334e664 |

## 3. Architecture

```
  one file: Qwen3-0.6B-Q8.llamafile
 ┌─────────────────────────────────────────────────────────────────────────┐
 │ "MZqFpD" header = valid Windows PE AND valid shell script (APE polyglot) │
 │  ├─ x86-64 code ─┐  llamafile main + patched llama.cpp + ggml + tinyBLAS │
 │  ├─ ARM64 code  ─┘  (built twice by cosmocc, "fat binary")               │
 │  └─ ZIP archive (stored, page-aligned by zipalign):                      │
 │       /zip/.args            default CLI args ("..." = user args)         │
 │       /zip/model.gguf       weights, mmap'd in place                     │
 │       /zip/ggml-cuda.so|dll, ggml-vulkan.so|dll  (full build only)       │
 └─────────────────────────────────────────────────────────────────────────┘
          │ run
          ▼
 ┌─ llamafile/main.cpp ──────────────────────────────────────────────────┐
 │ cosmo_args("/zip/.args") → pick mode: combined | --server | --chat | --cli
 └──────┬───────────────────────────────┬───────────────────────────────┘
        │                               │
 ┌──────▼──────────────┐   ┌────────────▼────────────────────────────────┐
 │ chatbot_*.cpp (TUI) │   │ llama-server (upstream tools/server, patched)│
 │ direct llama_decode │   │ cpp-httplib → queue → one slot loop          │
 └──────┬──────────────┘   └────────────┬────────────────────────────────┘
        └──────────────┬────────────────┘
               ┌───────▼────────────────────────────────────────────┐
               │ libllama + ggml graph (upstream)                    │
               ├────────────────────────┬───────────────────────────┤
               │ CPU backend            │ GPU backend via dlopen     │
               │ mul_mat → llamafile_   │ gpu_backend.c: find        │
               │ sgemm() → tinyBLAS     │ ggml-{cuda,rocm,vulkan}    │
               │ (variant picked by     │ DSO, call with ms_abi on   │
               │ CPUID at start-up)     │ Windows; Metal built on Mac│
               └────────────────────────┴───────────────────────────┘
        llamafile/sandbox.c: pledge (SECCOMP) + optional unveil (Landlock)
```

**Life of a request (own reading @334e664, server mode).**
1. **Start.** The OS runs the file. Windows sees a PE executable. Linux/macOS see a shell
   script, which extracts an 8 KB APE loader to `$TMPDIR/.ape-1.10` and uses it to map the right
   architecture's code into memory ([support.md](https://github.com/mozilla-ai/llamafile/blob/main/docs/support.md)).
2. **Arguments.** `main.cpp:373` calls `cosmo_args("/zip/.args", &argv)`, merging baked-in
   defaults with the user's flags. The mode is chosen (`main.cpp:23-29`).
3. **Hardware probe.** CPU features via CPUID pick the tinyBLAS variant (`sgemm.cpp`, the
   `GemmFuncs` constructor). With `--gpu auto`, `gpu_backend.c` tries to `dlopen` a GPU library,
   probes for a device, and skips to the next backend (or CPU) if none works.
4. **Weights.** `llamafile_open_gguf()` sees a `/zip/` path and calls `llamafile_open_zip()`
   (`llamafile.c:70`). It finds the stored (uncompressed) entry, warns if it isn't aligned
   (`llamafile.c:252-254`), and `mmap`s the region straight out of the executable
   (`llamafile.c:262`). No copy, no extraction.
5. **Serve.** `server_main()` (upstream llama-server) binds the socket, then the sandbox is
   installed (`stdio anet rpath`: accept but no connect, no writes, no exec).
6. **Request.** `POST /v1/chat/completions` goes through llama-server's queue and slot loop
   exactly as in llama.cpp: tokenize, prefill, decode, SSE out.
7. **Compute.** ggml's CPU `mul_mat` first offers the work to `llamafile_sgemm()` /
   `llamafile_mixmul()` (patch `ggml_src_ggml-cpu_ggml-cpu.c.patch`). If the types and shapes
   fit, tinyBLAS runs; otherwise ggml's own path runs.

## 4. Key techniques and how llamafile implements them

| # | Technique | What it means | How llamafile does it (source pointers @334e664) |
|---|---|---|---|
| 1 | **APE polyglot binary** | One file that is at once a Windows PE, a shell script and (via loader) an ELF/Mach-O program, for x86-64 and ARM64 | Built with Cosmopolitan's `cosmocc` (`build/config.mk`, `build/download-cosmocc.sh`). Loader: [cosmopolitan `ape/loader.c`](https://github.com/jart/cosmopolitan/blob/master/ape/loader.c). `assimilate` can turn it into a plain native binary ([technical_details.md](https://github.com/mozilla-ai/llamafile/blob/main/docs/technical_details.md)) |
| 2 | **Weights inside a ZIP, mmap'd in place** | Weights live in the executable but are still zero-copy | `zipalign` (submodule `third_party/zipalign`, ~500 lines) stores entries uncompressed and page-aligned (16 KB for Apple Metal). `llamafile_open_zip()` in `llamafile/llamafile.c:70-287` parses the central directory and `mmap`s at `off & -pagesz` (`:258-262`). Any ZIP64 tool can list the file (`unzip -vl`) |
| 3 | **Baked-in arguments** | The file "knows" its model and sampling defaults | `/zip/.args`, one arg per line; `...` is replaced by the user's args. Loaded by `cosmo_args()` at `main.cpp:373`. Docs: [creating_llamafiles.md](https://github.com/mozilla-ai/llamafile/blob/main/docs/creating_llamafiles.md) |
| 4 | **Run-time CPU dispatch** | One source, compiled several times for different ISAs, picked when the program starts | Each kernel family has a `.inc` body (`tinyblas_cpu_sgemm.inc`, `tinyblas_cpu_mixmul.inc`, `iqk_mul_mat.inc`) included by thin per-ISA files (`tinyblas_cpu_sgemm_amd_avx2.cpp`, `..._amd_zen4.cpp`, `..._arm82.cpp`, ...) compiled with different target flags. `sgemm.cpp:47-160` builds a function-pointer table from `X86_HAVE(AVX)`, `FMA`, `AVX2`, `AVX512F`, `AVX512_VNNI`, `AVX512_BF16` (Zen 4) and ARM HWCAP |
| 5 | **tinyBLAS CPU GEMM** | Register-blocked matrix multiply with no packing step, tuned for the shapes LLM prefill makes | `class tinyBLAS` in `llamafile/tinyblas_cpu.h:424-610`. `mnpack()` picks the largest output tile that fits the register file: **5×5** accumulators with 32 vector registers (AVX-512, ARM), **4×3** with 16 (AVX2), then recurses on the leftover edges. `gemm<RM,RN>()` gives each thread a contiguous range of tiles (`duty = ceil(tiles/nth)`), loads A and B rows straight from memory (no packing) and does fused multiply-adds into `Cv[RN][RM]`. Partial sums of each long chunk go onto a small stack and are merged like a binary counter: pairwise summation, which keeps float error low on long `k` (own reading). Quantized variants: `tinyBLAS_Q0_AVX`, `tinyBLAS_Q0_ARM` for Q8_0/Q4_0 |
| 6 | **MoE and IQ-quant kernels** | Faster expert matmul (`mul_mat_id`) and i-quants | `llamafile_mixmul()` (`tinyblas_cpu_mixmul.inc`) and `iqk_mul_mat*.cpp` (kernels originally by Iwan Kawrakow), hooked in by the ggml-cpu patch |
| 7 | **GPU without static linking** | A static, OS-neutral binary can't link CUDA, so GPU code is loaded at run time | `gpu_backend.c` searches for `ggml-{cuda,rocm,vulkan}.{so,dll}`: same directory → bundled `/zip/` (extracted to `~/.llamafile/v/<ver>`) → `$HOME` ([support.md](https://github.com/mozilla-ai/llamafile/blob/main/docs/support.md)). Calls go through `gpu_call_reg()` which uses `__ms_abi__` on Windows. About 15 patches add a `GGML_CALL` (`__ms_abi__`) macro to every ggml backend function pointer ([patches README](https://github.com/mozilla-ai/llamafile/blob/main/llama.cpp.patches/README.md)). On macOS, `metal.c` compiles the Metal module with Xcode tools at first run |
| 8 | **tinyBLAS for CUDA** | A small cuBLAS replacement so the bundled CUDA library stays small and needs no cuBLAS DLLs | `llamafile/tinyblas.cu` (GEMM, batched GEMM, matvec kernels); `cuda.sh:152` builds with `-DGGML_USE_TINYBLAS`; `--cublas` option links real cuBLAS instead. Release notes say tinyBLAS is the default even though some model families default to cuBLAS ([RELEASE.md](https://github.com/mozilla-ai/llamafile/blob/main/RELEASE.md)) |
| 9 | **Self-sandboxing** | After start-up, drop the right to connect out, write files or run programs | `llamafile/sandbox.c` wraps Cosmopolitan `pledge()` (SECCOMP-BPF on Linux) and `unveil()` (Landlock, Linux 5.13+). Server runs as `stdio anet rpath`; `--confine-reads` adds unveil; `--unsecure` turns it off ([security.md](https://github.com/mozilla-ai/llamafile/blob/main/docs/security.md)). Note: the default combined mode (TUI + server) **skips** the sandbox (`main.cpp:482-483`, own reading) |
| 10 | **Patch set over upstream** | Track llama.cpp closely without a hard fork | `llama.cpp.patches/patches/` holds ~50 `.patch` files applied by `apply-patches.sh` during `make setup`; `tools/check_patches.sh` checks them ([CONTRIBUTING.md](https://github.com/mozilla-ai/llamafile/blob/main/CONTRIBUTING.md)) |

**Upstreaming of tinyBLAS.** The CPU kernels went into llama.cpp in
[PR #6414 "ggml : add llamafile sgemm"](https://github.com/ggml-org/llama.cpp/pull/6414), merged
16 Apr 2024 (checked 2026-11-26). Since then, a plain llama.cpp CPU build already runs most of
them (`ggml/src/ggml-cpu/llamafile/sgemm.cpp` upstream). So "llamafile is faster than llama.cpp
on CPU" was true in early 2024 but is mostly no longer a distinguishing claim (my inference;
no recent head-to-head benchmark was found).

## 5. Support matrix
Source: [support.md](https://github.com/mozilla-ai/llamafile/blob/main/docs/support.md) @334e664
(checked 2026-11-26). The docs say the 0.10 series "has not been tested on every GPU and platform
yet", and AMD and Windows are best-effort.

| Area | Supported | Notes |
|---|---|---|
| OS | Linux 2.6.18+, macOS (Darwin 23.1+), Windows 10+ (x86-64 only), FreeBSD 13+, NetBSD 9.2+, OpenBSD 7.0-7.4 | One file for all of them |
| CPU | x86-64 **with AVX** (refuses to run without it); ARM64 ARMv8a+ | AVX2, FMA, F16C, AVX-512, VNNI, BF16 used when present. Owner's 6-core AVX2 CPU gets the `amd_avx2` path |
| NVIDIA | CUDA, compute capability **7.5+** (T4 = sm75 is OK), Linux, Windows, WSL | Bundled lib leaves out IQ-quant kernels; IQ layers silently stay on CPU |
| AMD | ROCm/HIP, Linux and Windows | Experimental; library not bundled, build or download separately; multi-GPU "may be broken on Radeon" |
| Apple | Metal on ARM64 Macs, on by default | Needs Xcode command line tools once |
| Other GPUs (incl. Intel) | Vulkan | Used by `--gpu auto` when no vendor backend works. No SYCL/oneAPI |
| Model formats | GGUF only (whatever the bundled llama.cpp reads) | No safetensors |
| Model families | Whatever the pinned llama.cpp supports (Qwen3/3.5, Llama, gpt-oss, Mistral, VLMs via mtmd ...) | Lags upstream by the time to the next sync |
| Extra modalities | Speech-to-text (whisperfile, transcribefile), images (diffusionfile), "decision models" (`/v1/systemone`) | Separate executables |
| File size | Windows can't run executables over 4 GB | Bigger models: use the bare `llamafile` binary + external `.gguf` |

## 6. API and deployment
- **API.** Inherited from llama-server: OpenAI-compatible `/v1/chat/completions`,
  `/v1/completions`, `/v1/embeddings`, `/v1/models`; an Anthropic-compatible Messages API;
  native llama.cpp endpoints (`/completion`, `/tokenize`, `/health`, `/metrics` ...); a web UI
  ([api.md](https://github.com/mozilla-ai/llamafile/blob/main/docs/api.md), checked 2026-11-26).
  Default address `127.0.0.1:8080`; `--api-key` / `--api-key-file` accepts `Authorization: Bearer`
  or `X-Api-Key`; `--api-prefix` for path prefixes; Unix sockets via `--host /path.sock`.
- **Modes.** Default = TUI chat + HTTP server together; `--server`, `--chat`, `--cli -p "..."`.
- **GPU choice.** `--gpu auto|nvidia|amd|apple|vulkan|disable` plus llama.cpp's `-ngl N`.
- **Deployment.** The point is "no deployment": copy one file. No official Docker image or
  Kubernetes story was found in the repo or docs (absence noted, not proven). Packaging your own
  model = `cp llamafile mymodel.llamafile && zipalign -j0 mymodel.llamafile model.gguf .args`.
- **Library use.** None. There is no C API of llamafile's own; embed llama.cpp instead.

## 7. Performance and weaknesses

| Claim | Number | Conditions | Source | Trust |
|---|---|---|---|---|
| tinyBLAS vs llama.cpp, CPU prompt eval | 30% to 500% faster | F16 and Q8_0 weights; biggest on ARMv8.2+ (Raspberry Pi 5), Alder Lake, Zen 4; vs llama.cpp of March 2024 | [justine.lol/matmul (31 Mar 2024)](https://justine.lol/matmul/) | Vendor claim; page fetch failed today, figures via search summary (checked 2026-11-26) |
| Same, one datapoint | 171 vs 118 prompt tok/s | i9-9900 (Skylake), TinyLlama 1.1B F16, llamafile 0.7 vs llama.cpp 2024-03-26 | same | Vendor claim |
| vs Intel MKL | ~2× faster for matrices that fit in L2 | Small prompts (< ~1,000 tokens); slower beyond | same | Vendor claim |
| Upstream PR | F16 prompt 13 → 52 tok/s (~5×); Q4_0/Q8_0 ~40% faster | i9-14900K, Mistral 7B F16, 215-token prompt | [llama.cpp PR #6414](https://github.com/ggml-org/llama.cpp/pull/6414) (checked 2026-11-26) | Author's numbers, accepted upstream |
| Decode (token generation) | No change | Decode is memory-bound; tinyBLAS helps prefill (matrix-matrix), not matvec | [The Register, 3 Apr 2024](https://www.theregister.com/2024/04/03/llamafile_performance_gains/) | Press report |
| 0.10.x vs current llama.cpp | **No benchmark found** | - | - | Unverified gap |

**Weaknesses.**
- **Serving = llama-server.** Same single-loop, slot-based design as llama.cpp, so the same flat
  throughput under many users (see [llama-cpp.md §7](llama-cpp.md)). Not a multi-user server.
- **Always behind upstream.** Each llama.cpp sync means re-applying ~50 patches; new models
  arrive weeks later. 0.10 dropped some "classic" features while rebuilding
  ([README_0.10.0.md](https://github.com/mozilla-ai/llamafile/blob/main/README_0.10.0.md)).
- **Big files.** The GPU-bundled binary alone is 351 MB; Windows caps executables at 4 GB.
- **Platform quirks.** zsh < 5.9, WINE/`binfmt_misc` and WSL need workarounds
  ([troubleshooting.md](https://github.com/mozilla-ai/llamafile/blob/main/docs/troubleshooting.md)).
- **Silent downgrades.** IQ-quant layers fall back to CPU on the bundled CUDA lib, and a GPU
  library with no device is skipped. Correct output, surprising speed.
- **tinyBLAS on GPU vs cuBLAS.** Smaller, but likely slower on large prefill GEMMs. Not measured
  by anyone I found (unverified).
- **AMD and Windows GPU are best-effort** by the makers' own words.

## 8. Strengths, weaknesses, when to choose it

| Strengths | Weaknesses |
|---|---|
| One file, no install, six OSes, two CPU architectures | Throughput ceiling of llama-server; no paged KV or scheduler of its own |
| Zero-copy weights straight out of the executable | Lags upstream llama.cpp; patch-set upkeep |
| Excellent CPU prefill kernels with run-time ISA dispatch | Large files; 4 GB Windows limit |
| Built-in syscall sandbox on Linux/OpenBSD | Sandbox is a no-op on macOS/Windows and skipped in combined mode |
| Apache-2.0 + MIT, readable C/C++ | AMD/Windows GPU best-effort; silent CPU fallbacks |

**Choose llamafile when:** you want to hand someone a model that "just runs", offline, on an
unknown laptop; demos, air-gapped use, archival of a model + engine together.
**Choose llama.cpp instead when:** you control the machine and want the newest models and flags.
**Choose vLLM/SGLang (or ULIE's target) when:** many users share a GPU.

## 9. What ULIE should take

| Item | Verdict | Why | ULIE link |
|---|---|---|---|
| llamafile code or Cosmopolitan as a dependency | **Do differently: don't reuse** | Cosmopolitan's static, OS-neutral model fights CUDA/HIP linking, needs ABI patches on every backend call, and adds a non-standard toolchain. ULIE ships per-platform binaries and Docker images | [ADR-0018](../../../adr/0018-build-and-dependencies.md), [ADR-0014](../../../adr/0014-deployment-and-hosting.md), [ADR-0003](../../../adr/0003-language-cpp-core-and-server.md) |
| Run-time ISA dispatch (`.inc` body + per-ISA thin files + function table at start-up) | **Copy idea** | Exactly what architecture §4.7 wants ("AVX2 baseline + AVX-512 variant chosen at start-up"); one source, no `#ifdef` forest; register each variant in the ops registry | [ADR-0004](../../../adr/0004-kernel-strategy-split-hybrid.md), [ADR-0008](../../../adr/0008-platform-support-tiers.md) |
| tinyBLAS register-blocked micro-kernel (tile by register count, no packing, pairwise sums) | **Copy idea (learning reference)** | Small (~200 lines for the float path), readable model for ULIE's own-GEMM learning milestone (FR-G7) and for prefill on CPU; compare against oneDNN. Credit Mozilla (Apache-2.0) if any code is copied | [ADR-0004](../../../adr/0004-kernel-strategy-split-hybrid.md), [ADR-0022](../../../adr/0022-licence-and-dependency-licence-policy.md) |
| Env switch to disable a fast path (`LLAMAFILE_DISABLE_SGEMM=1`) | **Copy idea** | Cheap A/B testing and bisecting of kernel bugs. ULIE: a per-op override key in config/env | [ADR-0021](../../../adr/0021-testing-and-benchmarking-approach.md), [ADR-0013](../../../adr/0013-configuration-flags-env-yaml.md) |
| Page-aligned, mmap'd weights; warn if misaligned | **Copy idea** | ULIE's `WeightSource` already mmaps; add an alignment check and a clear warning, as `llamafile.c:252` does | [ADR-0010](../../../adr/0010-model-formats-safetensors-then-gguf.md) |
| Post-bind syscall sandbox (no `connect`, no write, no exec) via seccomp + optional Landlock | **Copy idea (candidate for v1.x)** | Strong, cheap defence for a parser-heavy server (GGUF, JSON, Jinja). Not in ADR-0020 today; propose adding as a Could. Needs care: CUDA drivers make syscalls (ioctl, mmap) that a strict filter would block | [ADR-0020](../../../adr/0020-security-model.md) |
| Silent GPU → CPU fallback, per-layer CPU fallback for missing kernels | **Do differently** | ULIE's rule: fail at load unless `--allow-fallback`; a running model never moves to CPU | [ADR-0005](../../../adr/0005-backend-abstraction.md) |
| DSO search order (local dir → bundle → versioned cache → home) | **Copy idea, later** | Useful pattern when dynamic backend loading lands (deferred to v1.x) | [ADR-0005](../../../adr/0005-backend-abstraction.md) |
| Baked `.args` in the artefact | **Do differently** | ULIE uses versioned YAML + env + flags with strict unknown-key errors | [ADR-0013](../../../adr/0013-configuration-flags-env-yaml.md) |
| Patch-set-over-submodule upkeep | **Lesson** | Shows the cost of riding on someone else's engine: ~50 patches to re-apply per sync. ULIE owns its core instead | [ADR-0018](../../../adr/0018-build-and-dependencies.md) |
| As a benchmark | **Skip** | It is llama.cpp underneath; D20's llama.cpp baseline already covers it. Use only in the CPU-kernel study below | [D20](../../../decisions.md) |

## 10. Hands-on study plan
Total about 4 hours. Steps 1-4 run on the owner's 6-core AVX2 CPU; step 5 on a free Kaggle T4.
Versions pinned to 0.10.6 (checked 2026-11-26). Work in a scratch folder, not the repo.

**1. Run a prebuilt llamafile (20 min).**
```sh
mkdir -p ~/lf && cd ~/lf
wget https://github.com/mozilla-ai/llamafile/releases/download/0.10.6/llamafile-0.10.6-thin
wget https://github.com/mozilla-ai/llamafile/releases/download/0.10.6/zipalign-0.10.6
chmod +x llamafile-0.10.6-thin zipalign-0.10.6
wget https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
./llamafile-0.10.6-thin -m Qwen3-0.6B-Q8_0.gguf --cli -p "Explain the KV cache in 3 lines" -n 128
# if you see WINE/run-detectors errors: sh -c './llamafile-0.10.6-thin --version' or see troubleshooting.md
```
Note which tinyBLAS variant the log prints (expect an AVX2 one).

**2. Build your own single-file model and look inside (20 min).**
```sh
printf -- '-m\n/zip/Qwen3-0.6B-Q8_0.gguf\n-c\n4096\n...\n' > .args
cp llamafile-0.10.6-thin qwen3.llamafile
./zipalign-0.10.6 -j0 qwen3.llamafile Qwen3-0.6B-Q8_0.gguf .args
unzip -vl qwen3.llamafile          # the GGUF is "Stored", not deflated
./qwen3.llamafile --server --port 8080 &
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":32}'
grep -E 'Seccomp|NoNewPrivs' /proc/$(pgrep -f qwen3.llamafile | head -1)/status  # 2 = filter on
```

**3. Measure tinyBLAS on vs off (45 min).** Prefill is where it matters, so use a long prompt.
```sh
python3 -c "print('word ' * 900)" > long.txt
for off in 0 1; do
  LLAMAFILE_DISABLE_SGEMM=$off ./llamafile-0.10.6-thin -m Qwen3-0.6B-Q8_0.gguf \
    --server --port 809$off -t 6 & sleep 8
  curl -s localhost:809$off/completion -H 'Content-Type: application/json' \
    -d "{\"prompt\":\"$(cat long.txt)\",\"n_predict\":64,\"cache_prompt\":false}" \
    | python3 -c "import sys,json;t=json.load(sys.stdin)['timings'];print($off,t['prompt_per_second'],t['predicted_per_second'])"
  kill %1; sleep 2
done
```
Record prompt tok/s and decode tok/s, 3 runs each. Expect prefill to change and decode to stay
about the same. Repeat with an F16 GGUF, where the 2024 claims were biggest.

**4. Read the kernel (90 min).** Clone at the studied commit and read in this order:
`llamafile/sgemm.cpp` (dispatch table) → `llamafile/tinyblas_cpu.h:424-610` (`mnpack`,
`gemm<RM,RN>`) → `tinyblas_cpu_sgemm.inc` (which types reach tinyBLAS) →
`llama.cpp.patches/patches/ggml_src_ggml-cpu_ggml-cpu.c.patch` (the hook) →
`llamafile/llamafile.c:70-287` (ZIP + mmap). Then write a 60-line C++ toy: an AVX2 FP32 GEMM with
a 4×3 register tile and no packing, and compare it with a naive triple loop on 512×512×512.
```sh
git clone https://github.com/mozilla-ai/llamafile && cd llamafile && git checkout 334e664
```

**5. GPU on Kaggle T4 (45 min).** New notebook, accelerator "GPU T4 x1", internet on.
```sh
!wget -q https://github.com/mozilla-ai/llamafile/releases/download/0.10.6/llamafile-0.10.6 && chmod +x llamafile-0.10.6
!wget -q https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
!nvidia-smi --query-gpu=name,driver_version --format=csv
!./llamafile-0.10.6 -m Qwen3-0.6B-Q8_0.gguf --gpu nvidia -ngl 999 --cli -p "hello" -n 64 2>&1 | tail -20
```
Check the log for the CUDA backend and the offloaded layer count. Then run the step 3 timing
loop with `--gpu nvidia -ngl 999` vs `--gpu disable`. Optional: build `ggml-cuda.so` with
`llamafile/cuda.sh --cublas` and compare against the default tinyBLAS CUDA build to test the
unverified "tinyBLAS is slower than cuBLAS on prefill" item in §7.

**Write down:** a 10-line note with the measured tables; add the AVX2 numbers to ULIE's CPU
baseline sheet if useful.

## 11. Quiz

1. How can one file run on both Windows and Linux?
<details><summary>Answer</summary>Its header is a polyglot: Windows reads it as a PE executable;
Unix shells read it as a shell script, which starts a tiny APE loader that maps the right code
(x86-64 or ARM64) into memory. Cosmopolitan libc supplies one C library that works on all of them.</details>

2. Why does `zipalign` exist instead of using plain `zip`?
<details><summary>Answer</summary>The weights must be stored uncompressed and start on a page
boundary (16 KB for Metal) so they can be `mmap`'d straight out of the executable and handed to
CPU and GPU with no copy. Normal zip tools have no alignment option.</details>

3. tinyBLAS made prompt processing much faster but decode barely changed. Why?
<details><summary>Answer</summary>Prefill multiplies matrices by matrices (many tokens at once),
which is compute-bound, so a better GEMM micro-kernel helps. Decode is one token per step: a
matrix-vector product limited by memory bandwidth, so faster arithmetic doesn't help.</details>

4. In `tinyBLAS::mnpack`, why is the tile 5×5 on AVX-512 but 4×3 on AVX2?
<details><summary>Answer</summary>The tile's accumulators must stay in vector registers. AVX-512
(and ARM) have 32 registers, enough for 25 accumulators plus loads; AVX2 has 16, so 12
accumulators plus room for A and B loads.</details>

5. Name two things ULIE should copy and one it should do differently.
<details><summary>Answer</summary>Copy: run-time ISA dispatch (one source, per-ISA builds, function
table at start-up); a post-bind syscall sandbox; an env switch to turn a fast path off; the
register-blocked GEMM as a learning model. Differently: no silent GPU→CPU fallback (ADR-0005);
no Cosmopolitan single-file packaging (ADR-0014/0018).</details>

6. If llamafile's server is llama-server, what limits it with 50 concurrent users?
<details><summary>Answer</summary>The same things as llama.cpp: a fixed number of slots, one
engine loop, and no paged KV cache or token-budget scheduler, so throughput stays roughly flat
as users grow. Packaging does not change serving design.</details>

## 12. Sources
All checked 2026-11-26 unless noted.
- Repository and code @334e664: <https://github.com/mozilla-ai/llamafile> (files cited inline:
  `llamafile/main.cpp`, `llamafile/llamafile.c`, `llamafile/sgemm.cpp`,
  `llamafile/tinyblas_cpu.h`, `llamafile/gpu_backend.c`, `llamafile/cuda.c`, `llamafile/cuda.sh`,
  `llamafile/tinyblas.cu`, `llamafile/sandbox.c`, `llamafile/version.h`, `llama.cpp.patches/`)
- Releases: <https://github.com/mozilla-ai/llamafile/releases>, 0.10.6 assets
  <https://github.com/mozilla-ai/llamafile/releases/tag/0.10.6>
- Docs in repo: [technical_details.md](https://github.com/mozilla-ai/llamafile/blob/main/docs/technical_details.md)
  (note: its "compile CUDA with nvcc at run time" text describes older versions; 0.10 loads
  prebuilt libraries per `cuda.c` and support.md),
  [support.md](https://github.com/mozilla-ai/llamafile/blob/main/docs/support.md),
  [api.md](https://github.com/mozilla-ai/llamafile/blob/main/docs/api.md),
  [security.md](https://github.com/mozilla-ai/llamafile/blob/main/docs/security.md),
  [creating_llamafiles.md](https://github.com/mozilla-ai/llamafile/blob/main/docs/creating_llamafiles.md),
  [quickstart.md](https://github.com/mozilla-ai/llamafile/blob/main/docs/quickstart.md),
  [troubleshooting.md](https://github.com/mozilla-ai/llamafile/blob/main/docs/troubleshooting.md),
  [README_0.10.0.md](https://github.com/mozilla-ai/llamafile/blob/main/README_0.10.0.md),
  [RELEASE.md](https://github.com/mozilla-ai/llamafile/blob/main/RELEASE.md)
- Mozilla Hacks, "Introducing llamafile" (Nov 2023): <https://hacks.mozilla.org/2023/11/introducing-llamafile/> (not re-fetched)
- Mozilla.ai, "llamafile returns" (29 Oct 2025): <https://blog.mozilla.ai/llamafile-returns/>
- Justine Tunney, "LLaMA Now Goes Faster on CPUs" (31 Mar 2024): <https://justine.lol/matmul/>
  (fetch failed 2026-11-26; figures taken from search results quoting it: treat as unverified)
- llama.cpp PR #6414 "ggml : add llamafile sgemm" (merged 16 Apr 2024): <https://github.com/ggml-org/llama.cpp/pull/6414>
- The Register, "Llamafile performance gains" (3 Apr 2024): <https://www.theregister.com/2024/04/03/llamafile_performance_gains/> (via search result)
- Cosmopolitan APE loader: <https://github.com/jart/cosmopolitan/blob/master/ape/loader.c>; zipalign: <https://github.com/jart/zipalign>
