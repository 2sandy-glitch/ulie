# Provenance of the GPU kernels

**Owner:** Santhosh · **Status:** draft (T48) · **Last updated:** 2026-12-30 · **Applies to:** v0.3.0

Kernels that follow the source code of another project
([ADR-0022](../../../../docs/adr/0022-licence-and-dependency-licence-policy.md)). Papers that a
kernel follows are named in its header.

| File | Follows | Source that was read | Licence |
|---|---|---|---|
| `weights_q4_tensor_core.cu` | Marlin, Copyright (C) Marlin.2024 Elias Frantar | [marlin_cuda_kernel.cu](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu) at 1f25790 | Apache-2.0 |
| | Its version in vLLM, modified by Neural Magic | [csrc/quantization/marlin](https://github.com/vllm-project/vllm/tree/a072c124bf6ad490609466d358139f2653c2b32b/csrc/quantization/marlin) at a072c12 | Apache-2.0 |

## weights_q4_tensor_core.cu (T48)

No code is copied. The source was read while this kernel was written, so it counts as derived.
Paper: Frantar, Castro, Chen, Hoefler, Alistarh, "Marlin" ([arXiv 2408.11743](https://arxiv.org/abs/2408.11743)).

**From Marlin:** products of 16 rows, 16 outputs and 16 columns on tensor cores; up to four tiles of
rows for one read of the weights; codes that stay packed until they are in registers, where an OR
and a subtraction make them floats, two at a time.

| Marlin | This kernel | Reason |
|---|---|---|
| Weights in a layout of their own, permuted for the tiles | The rows of `ops/gemm_q4_args.h`; the columns of A are put in order instead | `q4_direct` reads the same weights, so one copy is enough |
| Blocks and warps split K and add their parts to C behind locks, or with atomic additions in vLLM | One warp adds all of K for its 16 outputs | No waiting, and the bits of a row do not depend on the other rows |
| The size of a tile along K follows the number of rows (128 up to 16 rows, then 64) | Always products of 16 columns, front to back | The same |
| Group scales multiply the 16-bit weights | The sum of a group is multiplied in FP32 | One rounding per group, not one per weight |
| FP16 activations and output; vLLM also has BF16 | BF16 activations, FP32 output | The engine computes in FP32 (D31) |
| `mma.sync` as inline PTX | `nvcuda::wmma` from the CUDA header `mma.h` | The same machine instruction through a documented interface |
| Symmetric weights; vLLM adds zero points | Both, one zero point per group | GPTQ and AWQ files |
