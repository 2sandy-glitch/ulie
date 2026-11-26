# Spike S1: FlashInfer from plain C++ on a T4

Throwaway code. Not part of the engine. The write-up, pass/fail rules and results are in
[docs/spikes/s1-flashinfer-t4.md](../../docs/spikes/s1-flashinfer-t4.md).

## What it checks

1. The T4's GPU, driver and CUDA versions (can a CUDA 13 build run? needs driver >= 580).
2. FlashInfer's paged **decode** and paged causal **prefill** kernels, called from one `.cu`
   file with only FlashInfer's headers. No Python, no PyTorch, no TVM-FFI.
3. Every output against an FP32 CPU reference (tolerance `1e-2 + 1e-2 * |ref|`).
4. Decode speed for 4 model-like shapes, as GB/s and % of the GPU's memory bandwidth.
5. compute-sanitizer memcheck, and how long one "edit, rebuild, rerun" loop takes.

## Files

| File | What it does |
|---|---|
| `s1_flashinfer.cu` | The test: 12 cases (7 decode, 5 prefill), CPU reference, decode timing. Exit 0 = all pass |
| `fetch_flashinfer.sh` | Shallow clone of FlashInfer at the pinned tag `v0.7.5.post1` into `third_party/` (git-ignored) |
| `Makefile` / `CMakeLists.txt` | Two ways to build the same file. Default arch `sm_75` |
| `env_report.sh` | Prints GPU, driver, highest CUDA the driver supports, nvcc, and the CUDA 13 yes/no |
| `run_on_gpu.sh` | Does all of the above on a GPU machine and writes `results/<date>-<host>.log` |
| `compile_in_docker.sh` | Compile-only check with no GPU, inside NVIDIA's CUDA devel images |
| `compile_with_wheels.sh` | Compile-only check with no GPU, no Docker, no system compiler: CUDA 13.5 nvcc from pip wheels + clang from `ziglang`. Also links, lists the kernels and runs the binary (expects a clean no-GPU error) |

## Cases

| Kernel | Shape (q heads / kv heads, head dim, page size) | Why |
|---|---|---|
| decode | MHA 8/8, d128, p16, kv lens 1, 17, 255, 1000 | Plain MHA; lengths that do and do not fill a page |
| decode | GQA4 32/8, d128 (Llama-3-8B) | Main target shape |
| decode | GQA4 32/8, d64 (Llama-3.2-1B) | Small model, head dim 64 |
| decode | GQA8 32/4, d64 (TinyLlama) | Group size 8 |
| decode | GQA4, page size 1 | Edge case for the page table |
| decode | GQA4, kv 8192 | Forces the split-KV path |
| decode | GQA7 14/2, d64 (Qwen2.5-0.5B) | Expected to be **rejected**: FlashInfer's decode dispatch has no group size 7 |
| prefill | MHA, GQA4 d128 and d64, ragged batch, chunked (q 128 on a 1024 prefix) | Tensor-core FA2 path on sm_75 |
| prefill | GQA7 Qwen2.5-0.5B | Does prefill take group 7? (prefill uses a runtime group size) |

## Run it

On Kaggle (Settings: Accelerator **GPU T4 x2** or T4, Internet **on**): the repo is private, so
zip this folder without `third_party/` and upload it as a private dataset `ulie-s1` (full steps
in the spike doc, section 7.2). Then one cell:

```
!rm -rf /kaggle/working/s1 && cp -r /kaggle/input/ulie-s1/s1-flashinfer-t4 /kaggle/working/s1 && cd /kaggle/working/s1 && bash run_on_gpu.sh
```

Anywhere with a GPU and nvcc (RunPod "PyTorch" or `nvidia/cuda:*-devel` image):

```
cd spikes/s1-flashinfer-t4 && bash run_on_gpu.sh
```

With no GPU, compile only (needs Docker, about 10 GB of images):

```
cd spikes/s1-flashinfer-t4 && ./compile_in_docker.sh
```

With no GPU and no Docker (what ran on 2026-11-27; result: P1 PASS, see the spike doc 8.1):

```
cd spikes/s1-flashinfer-t4 && ./compile_with_wheels.sh
```

Other archs: `ARCHS="75 80 89" bash run_on_gpu.sh`.
