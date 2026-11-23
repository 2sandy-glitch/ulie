# Platform support

"Support everything" is the goal, but one person cannot test everything to the same depth. So
platforms are in **tiers**, and the README is honest about which tier each one is in.

| Tier | Meaning |
|---|---|
| **Tier 1** | Full engine with own kernels. Tested at every release, benchmark numbers published |
| **Tier 2** | Full engine expected to work. Tested at some releases; results marked with the date tested |
| **Tier 3** | Reference path only (plain PyTorch, no custom kernels). Correct, slow. Tests run in CI on CPU |

## The matrix
| OS | CPU | GPU | Tier | How |
|---|---|---|---|---|
| Linux | x86-64 | NVIDIA (CUDA 12.x) | **1** | PyTorch CUDA + Triton |
| Linux | x86-64 | AMD (ROCm 6.2+) | **1** | PyTorch ROCm + Triton (Triton compiles to AMD GPUs) |
| Windows 10/11 | x86-64 | NVIDIA, through WSL2 | **1** | Same as Linux NVIDIA (WSL2 passes the GPU through) |
| Linux | ARM64 | NVIDIA (Grace Hopper GH200, Jetson Orin) | 2 | PyTorch aarch64 CUDA builds + Triton; Jetson uses NVIDIA's JetPack PyTorch |
| Windows 10/11 | x86-64 | NVIDIA, native | 2 | PyTorch CUDA for Windows + the community `triton-windows` package (official Triton is Linux only) |
| Windows 10/11 | x86-64 | AMD, native | 3 | AMD's PyTorch-on-Windows support is new; reference path until it's checked |
| macOS | ARM64 (Apple Silicon) | Apple GPU (MPS) | 3 | No Triton on Metal; reference path on MPS |
| Any | x86-64 / ARM64 | none (CPU) | 3 | Reference path on CPU; this is what CI runs |
| Linux | x86-64 | Intel GPU (XPU) | 3 | Reference path; Triton's Intel backend is a later option |

## GPU features that change what runs
| Feature | Needs | Engine behaviour without it |
|---|---|---|
| bf16 | NVIDIA Ampere (CC 8.0) or newer; AMD MI200/MI300, RDNA3 | Use fp16 |
| FP8 KV cache | NVIDIA Ada/Hopper (CC 8.9 / 9.0) or newer; AMD MI300 | Use int8 KV |
| Triton kernels | NVIDIA CC 8.0+ is officially supported by Triton; Turing (CC 7.5, e.g. the T4) works in practice for the kernels here and is tested; AMD with ROCm 6.2+ | Fall back to the reference path |
| GPU graphs | CUDA or ROCm through `torch.cuda.graphs` | Run steps eagerly |
| Older NVIDIA (Pascal, e.g. Kaggle's P100, CC 6.0) | not supported by Triton | Reference path only. **Pick the T4 on Kaggle, not the P100** |

## How the code stays portable
- **One backend interface** (`tinyserve/backends/`) with three implementations:
  - `cuda`: NVIDIA, Triton kernels plus CUDA-only extras.
  - `rocm`: AMD, the same Triton kernels plus ROCm-tuned settings.
  - `reference`: plain PyTorch, any device.
- **Triton is the main portability tool.** One kernel source compiles for NVIDIA and AMD. Tuning settings (block sizes, warps; AMD wavefronts are 64 wide, NVIDIA warps 32) are chosen per vendor with autotuning.
- **The rest of the engine is vendor-free:** scheduler, block manager, models, API and sampling never import vendor modules. A test enforces this (NFR-X5).
- **Detection at start-up:**
  - `torch.version.cuda` / `torch.version.hip` give the vendor.
  - Compute capability or GPU arch gives the features.
  - A Triton import check confirms kernels can run.
  - The result is logged and shown at `/health`.

## Where each tier gets tested
| Platform | Test machine |
|---|---|
| Linux + NVIDIA | Kaggle / Colab T4 (free) for building; rented L4, A10, RTX 4090, A100 or H100 by the hour for final numbers |
| Linux + AMD | Rented MI300X or Radeon RX 7900 by the hour (AMD Developer Cloud or a GPU cloud; check current prices first) |
| Windows + NVIDIA | WSL2 on any Windows NVIDIA box; native Windows on a rented Windows GPU VM when available |
| ARM64 + NVIDIA | Rented GH200, when available, at a release; otherwise marked "not tested this release" |
| CPU (all OS) | GitHub Actions: Linux, Windows and macOS runners, reference path |

All version numbers and platform claims here are re-checked against the current PyTorch, Triton
and ROCm docs when the first code lands (v0.1), and updated if anything has changed.
