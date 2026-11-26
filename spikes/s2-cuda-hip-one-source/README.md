# Spike S2: one kernel source for CUDA and HIP

Throwaway code. It answers one question: can the same kernel source build and pass on both
NVIDIA (CUDA) and AMD (HIP)? The full write-up, pass/fail rules and results are in
[docs/spikes/s2-cuda-hip-one-source.md](../../docs/spikes/s2-cuda-hip-one-source.md).

## Files

| File | What it is |
|---|---|
| `vendor.h` | The only file that knows CUDA vs HIP. Renames `cuda*` calls to `hip*` and wraps the warp shuffle (llama.cpp `vendors/hip.h` pattern) |
| `kernels.cuh` | RMSNorm and paged decode attention (fp16 KV, GQA). Templated on warp size `W` (32 or 64). No inline asm |
| `ref.h` | Plain C++ CPU references (fp32 and fp16 RMSNorm, paged and contiguous attention) and a fixed-seed RNG |
| `half_host.h` | fp16 / bf16 bit conversions on the CPU (no vendor headers) |
| `safetensors.h` | Tiny safetensors reader and writer (F32 / F16 / BF16) for the vertical slice |
| `fixture.h` | Writes `build/slice.safetensors` (one Qwen2.5-0.5B-shaped norm weight + fp16 input with an fp16-overflow row, RK-14) and loads it |
| `test_main.cu` | Runs both kernels on the GPU, compares with `ref.h`, prints `RESULT: PASS/FAIL` |
| `cpu_check.cpp` | No GPU needed. Checks the paged reference against naive contiguous attention |
| `lint.sh` | Greps for CUDA-only habits (inline asm, raw `__shfl*_sync`, `0xffffffff`, literal 32 lanes) |
| `Makefile` | All build targets below. Output goes to `build/` (git-ignored) |

## Commands

| Where | Command | Needs |
|---|---|---|
| Any machine | `make lint` | bash, grep |
| Any machine | `make cpu-check` | any C++17 compiler |
| No host compiler, Docker present | `docker run --rm -v "$PWD":/s2 -w /s2 alpine:3.22 sh -c 'apk add -q g++ make bash && make cpu-check; rc=$?; rm -rf build; exit $rc'` | Docker, ~150 MB of packages |
| Any machine with Docker | `make docker-cuda-compile` | Docker, ~4.7 GB (compressed) image `nvidia/cuda:13.5.0-devel-ubuntu24.04` |
| Any machine with Docker | `make docker-hip-compile` | Docker, ~9.0 GB (compressed) image `rocm/dev-ubuntu-24.04:10.2.0-full` |
| NVIDIA GPU (Kaggle T4) | `make cuda CUDA_ARCHS=75 && ./build/s2_cuda` | nvcc |
| AMD GPU (MI300X) | `make hip HIP_ARCHS=gfx942 && ./build/s2_hip` | hipcc (ROCm) |

Exit codes of the GPU test: 0 = PASS, 1 = a numeric check failed, 2 = runtime error (no device,
launch failure).

## Status (2026-11-27)

Lint and `cpu-check` pass locally. CUDA/HIP compile and GPU runs not yet done; see section 8 of the spike doc. For P3/P4 without the big local images, use the GitHub Actions job (doc 7.1b) or pip-wheel nvcc (doc 7.1c).

## Limits (on purpose)

- Kernels are simple and slow. Speed is not the question here.
- fp32 activations, fp16 KV only. No bf16 (T4 has no bf16 compute).
- Only one vendor header. A real engine puts it under `src/backends/` (NFR-X6 rule).
