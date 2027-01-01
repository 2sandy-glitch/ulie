# Module: kernels

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/backends/cuda/kernels/` (vendor headers allowed). Part of [architecture v2](../README.md).

## Purpose

ULIE's own maths code: CPU reference kernels for every op, and GPU kernels written once in CUDA
C++ and built for both CUDA and HIP. Vendor libraries do GEMM; ULIE writes the memory-bound and
serving-specific ops (D10).

## Kernels in v0.1.0

| Op | CPU twin | GPU kernel (generic, rank 3) | Notes |
|---|---|---|---|
| Embedding lookup | yes | yes | |
| RMSNorm | yes | yes | one block per row; FP32 accumulation |
| RoPE | yes | yes | default and llama3 scaling |
| SiLU-mul | yes | yes | gated MLP activation |
| Residual add | yes | yes | |
| Paged KV write | yes | yes | writes K and V into blocks via the page table |
| Paged decode attention | yes | yes | one query token over paged KV; split-KV for long contexts |
| Simple paged prefill attention | yes | yes | correct first, not fast |
| Sampler | yes | yes | greedy, temperature, top-k, top-p with Philox |
| GEMM | plain C++ | vendor BLAS | not our kernel on GPU |

## Rules (D31)

- Only `vendor.h` differs between the CUDA and HIP builds.
- Warp size from `ULIE_WARP` (compile time); lane masks are `lane_mask_t` (64-bit on HIP).
- No inline PTX, no literal `32` for warp size, no `0xffffffff` masks.
- Accumulate in FP32. Inputs read sizes from device memory (graph-safe, D29).
- Each kernel file registers its entries in the [ops registry](ops-registry.md).
- Ported ideas are credited in `src/backends/cuda/kernels/PROVENANCE.md`.

## Performance rules

Added by Santhosh, 2026-12-04. Targets are set from the first measured runs on the A4000 and the
3050, never guessed.

| Rule | What it means | How it is checked |
|---|---|---|
| Memory coalescing | Neighbouring threads read and write neighbouring addresses along the fastest-changing dimension; 16-byte vector loads where alignment allows; paged KV blocks laid out so one warp reads one block row in one go | `ulie bench` (T29) reports each kernel's bandwidth as % of the device's measured roofline; after the first A4000 run, a minimum % is written here for decode kernels and a drop below it is a regression |
| Occupancy | Enough warps resident per SM/CU to hide memory latency. Block sizes are multiples of `ULIE_WARP`, never a literal 32; register use kept under the limit that halves occupancy | The T26 resource report lists registers, spills, shared memory and theoretical occupancy per kernel per architecture |
| Kernel fusion | Join steps that would otherwise write to and re-read from device memory. Fuse only when a profile shows the gain | Every fused kernel keeps its unfused path in the ops registry, passes the same CPU-twin grid, and has a fused vs unfused A/B in the results JSON |

Planned fusions: SiLU-mul (v0.1), add + RMSNorm and QK-norm + RoPE + KV write (after a profile),
FlashAttention-style paged prefill (T54, v0.4). Decode graphs (v0.2) cut launch overhead
([ST1](models.md#as-built-st1-branch-featst1-decode-graphs)).

## Interface sketch

```cpp
// src/backends/cuda/kernels/gpu/rms_norm.cu  (built by nvcc and hipcc)
template <typename T>
__global__ void rms_norm_kernel(const T* x, const T* w, T* y, const int32_t* num_rows,
                                int hidden, float eps);
void launch_rms_norm(const OpArgs&, Stream&);   // registered as rank-3 entry

// src/backends/cuda/kernels/cpu/rms_norm.cpp
void rms_norm_ref(TensorView x, TensorView w, TensorView y, float eps);  // CPU twin
```

## As built (T22, branch feat/T22-kernels)

`src/backends/cuda/kernels/basic_ops.cu`, FP32, one source for CUDA and HIP; entry points in
`gpu_ops.h`; registered as `generic` (rank 3).

| Kernel | Launch | Match with the CPU twin (A4000) |
|---|---|---|
| Embedding | one block per token | bit for bit. An id outside the vocabulary gives a zero row and adds to an optional device counter (a kernel cannot return a Status per token) |
| RMSNorm | one block per row, `block_reduce` (FP32) | within (n + 8) ulp: the CPU twin sums in double |
| Residual add | grid-stride | bit for bit |
| SiLU-mul | grid-stride, `expf`, no fast math | within 4 ulp, including gates where exp under- or overflows |
| RoPE (half rotation) | one block per token | bit for bit: same float angle, cos/sin in double rounded once, `__fmul_rn`/`__fadd_rn` so no FMA |

Tests: `tests/unit/backend_gpu/gpu_kernels_test.cpp` with the T21 poison harness; 20 repeated
runs pass. The warp rules are a check now: `scripts/check_gpu_kernel_rules.sh` (ctest
`guards.gpu_kernel_rules`, pre-commit) fails on the `warpSize` built-in, raw shuffles or ballots
and 32-lane masks outside `gpu_compat.h` and `vendor.h`. HIP compiles for gfx90a and gfx1100.

The embedding test found a T20 bug once: a synchronous upload from pageable memory could still
be in flight when a kernel on a non-blocking stream read it (fixed in T20; see its commit).

## As built (T23, branch feat/T23-paged-attention)

`src/backends/cuda/kernels/paged_attention.cu`, FP32, one source for CUDA and HIP; entry points
and the `PagedKvView` / `PagedAttentionArgs` structs in `gpu_ops.h`. The KV layout is the CPU one
(D30, `backends/cpu/attention/paged_kv.h`), so a block can move between the two without reshaping.

| Kernel | Launch | Match with the CPU twin (A4000) |
|---|---|---|
| Paged KV write | one block per token | bit for bit, and no slot outside the written ones changes. A bad slot is skipped and counted; the CPU twin stops at the first one instead |
| Paged attention | one block per (token, query head); each warp walks every n-th key with an online softmax; the warps merge through shared memory | within a bound derived from FP32 rounding (score error (d + 2)uS, weight error 2e_s + (2n + 16)u, output (2r + nu)·max\|v\|), against the double oracle `paged_attention_ref` |

The attention takes any flattened batch, so it serves decode (one token per sequence) and is
correct, not fast, for prefill. head_dim up to 256 (`kMaxPagedHeadDim`). A token whose
page-table row, position or block ids are invalid gets a zero output and adds to an optional
device counter. One block reads all of a sequence's keys; long decode contexts are split over
blocks since ST7 (see [As built (ST7)](#as-built-st7-branch-featst7-split-kv)). Not in the ops
registry yet; the CPU paged ops are not either (T25 wires both).

Tests: `tests/unit/backend_gpu/gpu_paged_attention_test.cpp`: 6 head layouts (MHA, GQA, MQA,
head_dim 1 to 256, block sizes 1 to 16), page tables shuffled over a pool with spare blocks,
decode batches and shuffled mixed batches, bad tokens and bad slots, refused shapes. 20 repeated
runs pass. Two deliberate bugs (wrong KV head, last key dropped) both fail the grid. HIP compiles
for gfx90a (wave64) and gfx1100 (wave32).

## As built (T24, branch feat/T24-prefill-sampler)

Simple paged prefill attention, in `kernels/paged_attention.cu`: `paged_prefill_attention` takes
the T23 arguments plus host-built tiles (`PrefillTile`: up to `kPrefillTile` = 8 consecutive
tokens of one sequence). One block of 512 threads per (tile, query head) stages 16 keys and values
at a time in shared memory; warp w runs the online softmax of token w over them, skipping keys past
its position. So a tile reads each key once instead of once per token. It matches the double
oracle within the T23 bound, in prefill layout and in shuffled (chunked, mixed) batches; a token
of another sequence in a tile gets zeros and is counted; a malformed tile writes nothing. No
tensor cores and no split-KV: correct first; the FlashAttention-style kernel is T54.

The GPU sampler (`kernels/sampler.cu`) is described in [sampler.md](sampler.md#gpu-sampler-t24).

Checks: two planted bugs (no causal mask, wrong KV head) both fail the prefill grid; 36/36 GPU
tests, 20 repeats of the paged and sampler tests without a failure; HIP compiles for gfx90a and
gfx1100.

## As built (ST8, branch feat/ST8-bf16-weights)

16-bit weights on the GPU (#59). The large weights are stored in BF16 or FP16; activations, the
output and every sum stay FP32. Merged into `dev/dec-2026` on 2026-12-22 (PR #167).

| Op | Where | What |
|---|---|---|
| `gemm_w16_vendor` | `blas/gpu_gemm_w16.cu` | Rounds the activation rows to the weight format into a scratch buffer, then calls the vendor `GemmEx` (BF16 or FP16 in, FP32 out, FP32 accumulation; tensor cores where the device has them) |
| `gemm_w16_generic` | same | ULIE's own 16x16 tiled kernel: reads A in FP32 and W in 16 bits, widens W on load, sums in FP32. Always available |
| `embedding_w16` | `kernels/weights16.cu` | Token lookup from a 16-bit table, widened exactly to FP32. Bad ids give a zero row and are counted, as the FP32 lookup |
| Conversions | `kernels/half_bits.cuh` | BF16/FP16 to and from FP32 on raw `uint16_t` bits, with the rules of the host versions in `ulie/dtype.h` (round to nearest even, NaN stays NaN, FP16 overflow to infinity). No vendor half type, so CUDA and HIP build the same source (D31) |

Checked on the RTX A4000 (`tests/unit/backend_gpu/gpu_gemm_w16_test.cpp`): the GEMM grid (m, n, k
from 1 to 100 plus ragged, decode-row and long-k shapes, beta 0 and 1, padded leading dimensions,
poison-filled buffers) passes 435 cases each for generic BF16, generic FP16, vendor BF16 and vendor
FP16 against `gemm_ref` on the widened weights. The vendor twin also rounds A to 16 bits; a product
of two 16-bit values is exact in FP32, so the FP32 summation bound applies unchanged. The
embedding widens exactly, including infinity, signed zero and the smallest subnormal. The FP32
GEMM grids are unchanged (1730 cases each).

Speed and agreement with Hugging Face: [backend-cuda-hip](backend-cuda-hip.md#as-built-st8-branch-featst8-bf16-weights).

## As built (ST7, branch feat/ST7-split-kv)

Split-KV decode attention (#65, D48), in `kernels/paged_attention.cu`. Merged into `dev/dec-2026`
on 2026-12-22 (PR #168).

Before ST7, one user's decode step ran one block per query head (16 blocks per layer for Qwen3-0.6B
on a 48-SM card), and each block walked the whole context alone. `paged_attention_split()` also cuts
each token's keys into ranges:

| Step | Launch | What |
|---|---|---|
| Split | one block per (token, query head, range) | The T23 kernel over keys `[r x len, (r + 1) x len)`; writes an unnormalised partial result (running max, sum of exponentials, weighted sum of values) to a workspace instead of the output |
| Merge | one block per (token, query head) | Combines the ranges exactly, with the same rescaling the kernel uses to merge its warps |

| Rule | Value |
|---|---|
| Number of ranges | 1 when the longest context in the step fits one chunk, else ceil(longest context / chunk), capped by the workspace (`split_kv_count`) |
| Fits one chunk | The old one-block-per-head kernel runs unchanged |
| Workspace | `SplitKvWork` in `gpu_ops.h`; at least tokens x heads x ranges x (head_dim + 2) floats. Missing or too small is `kInvalidArgument` |
| Bad tokens | An empty range or a bad token writes an empty partial, so a bad token still gets a zero output and is counted once |
| Prefill | Not split: decode-only path |

Checked on the RTX A4000 (`gpu_paged_attention_test.cpp`, `GpuSplitKv`): three shapes (GQA
128-dim, odd 40-dim with block size 3, MQA 256-dim), contexts of 1 to 8,191 keys in one step,
chunks of 256, 100 and 64 and a cap that forces ranges longer than the chunk, shuffled pages, a
mixed batch and bad tokens, all within the derived FP32 bound plus one rescaled merge per range.
`ulie_backend_gpu_tests` 41/41. HIP compiles for gfx90a and gfx1100 with `-Werror`.

Qwen3-0.6B FP32, one user, chunk 256 ([results](../../../results/models/2026-12-22-pc-1-split-kv/README.md)):

| Prompt | Decode tok/s, split off | Decode tok/s, split on |
|---|---|---|
| ~77 tokens | 40.3-43.9 | 40.0-50.8 (one chunk: old kernel, noise) |
| ~947 tokens | 23.4-25.4 | 37.0-40.8 (1.6x) |
| ~3,410 tokens | 14.6-16.5 | 33.0-34.5 (2.2x) |

The model-side setting (`split_kv_chunk`, `split-kv-chunk`) is on the [models](models.md#as-built-st7-branch-featst7-split-kv) page.

## As built (T38, 2026-12-24)

Sliding-window attention on the GPU, in `kernels/paged_attention.cu`, with the CPU rule of
[T37](backend-cpu.md): a query at position p sees keys `max(0, p - window + 1) .. p`
(`PagedAttentionArgs::window`, 0: full causal attention).

| Kernel | Change |
|---|---|
| Decode | Starts at the first visible key |
| Split-KV | Ranges are cut from each token's first visible key; the caller passes the longest *visible* context, so a windowed layer uses fewer ranges |
| Prefill | A tile starts at the first key any of its tokens sees; each token skips the keys before its own window |
| Checks | Blocks wholly before the window are neither read nor checked, so they may be freed (`-1`). A bad block inside the window still gives a zero output and is counted once |
| No window | Same start key, ranges and key order as before |

`GpuLlamaModel` reads each layer's window from `models/attention_window.h`; its refusal of windowed
models is gone. `Engine::create` now sets `kv_free_window` from the model config for every runner, so
the GPU frees out-of-window blocks too. This is as safe as on the CPU: `GpuModelRunner::execute`
returns after the stream is synchronised, so no queued kernel still reads a freed block, and later
steps do not look at it.

Checked on the RTX A4000:

| Check | Result |
|---|---|
| `GpuSlidingWindow` grids against the double oracle | Decode and prefill: 6 shapes, 9 windows (1 to 1000). Split-KV: contexts to 8,191 keys, 6 windows, 2 chunk settings. Freed blocks before the window, and one inside it, on all three paths |
| `GpuTwin`, windowed Qwen2 (layer 1 only) and Mistral | Every layer output within the CPU bound, with the fast and the generic kernels |
| `GpuWindowedEngine` | Same ids as the CPU engine with chunked prefill, prefix caching and preemption; at most 3 blocks held per request |
| Goldens `tiny-qwen2.5-swa`, `tiny-mistral`, `tiny-mistral-swa` | Hugging Face ids, alone and through the engine; both windowed ones also with each fast kernel off |

`ctest -LE golden` 900 of 900 (20 skipped) and `ulie_gpu_golden_tests` 94 of 94 (4 skipped, no extra model)
pass with CUDA. HIP compiles for gfx90a and gfx1100 with `-Werror`; no AMD GPU run.

## As built (T47, branch feat/T47-int4-direct)

INT4 weights of GPTQ and AWQ checkpoints on the GPU, without tensor cores. A local draft of RFC-0008, which is
still in review. `kernels/weights_q4.cu`, one source for CUDA and HIP.

| Op | Used | What |
|---|---|---|
| `gemm_q4_direct` | Up to 32 rows | Multiplies straight from the packed weights, read once per 8 rows; sums in FP32 |
| `gemm_q4_widen` | More rows | Widens rows into a 32 MB buffer (`dequant_q4`), then runs the FP32 GEMM |

| Rule | Value |
|---|---|
| Layout | `ops/gemm_q4_args.h`: two codes per byte, one FP16 or BF16 scale and one zero point per group |
| Groups | 32, 64, 128 columns or the whole row |
| Choice | `ops/q4_pick.h`, from the number of rows. 32 is the INT8 value, not a measured one |
| Override | `force-impl gemm:q4_direct` or `gemm:q4_widen` serves every number of rows |

Not measured yet: the switch point, model speed, and any run on the RTX A4000. No AMD card has run it.

## As built (T48, branch feat/T48-int4-prefill)

INT4 weights times many rows on NVIDIA tensor cores. A local draft of RFC-0008, which is still in review. No GPU
has run it yet. `kernels/weights_q4_tensor_core.cu`; the design follows Marlin, with the differences listed in
[PROVENANCE.md](../../../src/backends/cuda/kernels/PROVENANCE.md).

| Part | `gemm_q4_tensor_core` |
|---|---|
| Runs on | NVIDIA sm_80 and newer: tensor cores that take BF16. Other GPUs use `gemm_q4_widen`, and the log line says why |
| Used | More than 32 rows, in place of `gemm_q4_widen` |
| Activations | Rounded to BF16 once, into scratch memory of the caller, in tiles of 16 rows and 16 columns (`q4_tile_values`) |
| Weights | The packed rows of T47, turned into BF16 in registers |
| Sums | FP32: one sum per group, multiplied by the group's scale |
| Work | A warp computes 16 outputs for up to 64 rows; a block has four warps |
| Instruction | `nvcuda::wmma` from the CUDA header `mma.h`, so there is no inline PTX |
| Error | `gamma(2 min(group, k) + groups + 3) * S` plus the rounding of the activations; derived in `gpu_q4_test.cpp` |

**A row does not depend on its neighbours.** One warp adds all of K for its outputs, front to back, in products of
16 columns. The number of rows decides only how many tiles and blocks run. So a row has the same bits alone and in
any batch. The tests called `ARowDoesNotDependOnItsNeighbours` check this for `gemm_q4_tensor_core` and
`gemm_q4_direct`.

**Three ranges.** `gemm_q4_widen_bf16` (RFC-0008, rollout step 5) widens the weights to BF16 for the 16-bit vendor
GEMM. It rounds the weights and the activations. It may win for the longest batches; that is a question for the
benchmark. `Q4SwitchPoints` in `ops/q4_pick.h` holds both points, for NVIDIA sm_80 and newer:

| Rows | Kernel | Switch point |
|---|---|---|
| Few | `gemm_q4_direct` | `direct_rows` = 32, the INT8 value, not measured |
| More | `gemm_q4_tensor_core` | `tensor_core_rows`: **off** until a measurement on our GPUs sets it |
| Most | `gemm_q4_widen_bf16` | Not used until then, except by name |

Limits of the rule on neighbours:

- Each switch point changes the kernel, so the last bits of a row can change there: at `direct_rows`, and at
  `tensor_core_rows` once it is set. To use one kernel for every number of rows, set `force-impl` to
  `gemm:q4_tensor_core` or `gemm:q4_direct`.
- `gemm_q4_widen` and `gemm_q4_widen_bf16` end in the vendor GEMM, and so do the LM head and weights in 16 bits. The
  rule does not cover them, so it does not cover a whole model.

No kernel spills registers, in the CUDA builds and in the HIP builds for the five CI architectures. On devices with
64-lane warps (gfx90a, gfx942) a warp of `gemm_q4_direct` computes the 8 x 4 and 4 x 4 tiles in parts of 2 x 2, because
a whole tile does not fit in its registers. The parts give the same bits, but read the weights once per two rows.

Not measured yet: any run on a GPU, and which kernel is fastest for how many rows.

## Depends on

[core](core.md), [ops-registry](ops-registry.md). Built into [backend-cpu](backend-cpu.md) and
[backend-cuda-hip](backend-cuda-hip.md).

## Build days

| Day | Date | Work |
|---|---|---|
| 2-5 | 2026-12-01 to 2026-12-04 | CPU twins for all ops (with the CPU backend) |
| 10-12 | 2026-12-09 to 2026-12-11 | GPU embedding, RMSNorm, RoPE, SiLU-mul, add, KV write, decode attention |
| 13-14 | 2026-12-12 to 2026-12-13 | Prefill attention, sampler, HIP compile clean |

## Tests

- Every GPU kernel vs its CPU twin over a shape grid (head dims, block sizes, odd lengths).
- NaN poison in unused memory and canary bytes around outputs; shuffled page order for paged ops.
- Mutation self-test: a deliberately broken kernel must fail (`ulie selftest --mutants`).
- Per-kernel bandwidth as % of the device's measured roofline, reported by `ulie bench`.

## Not in v0.1.0

Fused `add_rmsnorm` and `qknorm_rope_kvwrite` (after a profile), int8 KV (v0.2), INT4 GEMM,
own FlashAttention-style prefill, tensor-core variants.

## As built: T26 resource report (2026-12-11)

`make gpu-report` and the CI GPU jobs report every kernel on every target (see
[building.md](../../developer-guide/building.md#kernel-resource-report-t26)). First run, CUDA 13.5
and ROCm 7.2.4, all 12 kernels: no spills on any of the 7 CUDA targets (sm_75 to sm_120, plus
sm_120 PTX) or the 5 AMD targets. On sm_86 (RTX A4000):

| Kernel | Registers | Shared memory (bytes) | Theoretical occupancy |
|---|---|---|---|
| embedding, add, silu_mul, rms_norm, rope | 14-36 | 0-256 | 100% (warp-limited) |
| gemm_generic | 38 | 2,176 | 100% |
| paged_kv_write | 20 | 0 | 100% |
| paged_attention (decode) | 48 | 5,156 | 83% (register-limited) |
| paged_prefill | 56 | 40,996 | 67% (register-limited, 2 blocks of 512) |
| sample | 40 | 11,312 | 100% |

The two attention kernels are the first candidates if a profile asks for more occupancy.

## Decisions

D7, D10, D31, [ADR-0004](../../adr/0004-kernel-strategy-split-hybrid.md) (amended).
How to add one: [developer-guide/adding-a-kernel.md](../../developer-guide/adding-a-kernel.md).
