# Spike S1: FlashInfer from plain C++ on a T4, plus the T4 driver check

| Field | Value |
|---|---|
| Status | Built. Local compile check (P1) **passed** on 2026-11-27 (section 8.1). GPU run not yet done |
| Owner | Project owner |
| Written | 2026-11-26 |
| Code | [spikes/s1-flashinfer-t4/](../../spikes/s1-flashinfer-t4/README.md) |
| Feeds | [D10](../decisions.md) (FlashInfer as the NVIDIA fast path), NFR-SC34 and NFR-P11 in [nfr.md](../nfr.md), FR-G11 and E3.3 in [plan/milestones.md](../design-history/milestones.md) |

## 1. Question

Two questions that share one Kaggle session:

1. **Driver (S0 part).** Which NVIDIA driver and CUDA version do the free Kaggle and Colab T4s
   have? A CUDA 13 build needs driver **>= 580**.
2. **FlashInfer.** Can we call FlashInfer's paged decode and paged prefill kernels from plain
   C++ (nvcc, headers only, no Python, no PyTorch, no TVM-FFI) on a T4 (sm_75), and do they give
   correct numbers for our shapes?

Side measures from the same run (cheap, and RK-27 asks for them): is `compute-sanitizer`
there, and how long does one "edit, rebuild, rerun" loop take on Kaggle.

## 2. Why (the risks)

| Risk ([risks.md](../risks.md)) | What this spike answers |
|---|---|
| **RK-13** T4 driver below 580, so CUDA 13 builds do not run | Records the real driver on Kaggle and Colab. Decides CUDA 12.x vs 13.x as the T4 package (NFR-SC34) |
| **RK-25** FlashInfer cannot be used from plain C++, or not on sm_75 | Builds and runs decode + prefill from one `.cu` file, checks numbers, lists which ops work |
| **RK-27** slow GPU edit-build-test loop with no local GPU | Times one cold build and one rebuild + rerun on Kaggle; checks for compute-sanitizer |
| RK-22 (informs) own decode kernel too slow | Gives a FlashInfer decode GB/s number on the T4: the bar our own kernel is compared to |

What we know before the run:

| Belief | Evidence today | If false |
|---|---|---|
| Kaggle T4 driver is >= 580 | One dated Kaggle output shows 535; current value unknown | CUDA 12.x becomes the T4 package |
| FlashInfer attention headers need only the CUDA toolkit | `include/flashinfer/attention/*.cuh` include only CUDA and std headers (checked 2026-11-26, tag v0.7.5.post1) | We would need TVM-FFI or Python at build time |
| FlashInfer works on sm_75 | Its README says "not all features are supported across all compute capabilities" | Own prefill is the NVIDIA default (D10 fallback) |

## 3. Time-box

| Part | Budget |
|---|---|
| Code (test file, scripts) | Done before this write-up |
| Local compile-only check in a CUDA container | 1 hour |
| Kaggle T4 session (driver, build, run, sanitizer, loop time) | 2 hours, inside the free quota |
| Colab T4 driver check only | 15 minutes |
| Fixing a failed build or wrong numbers | 0.5 day. After that, stop and record FAIL |

Phase 0b cut rule ([risks.md](../risks.md)): if Phase 0b runs past two weeks, the FlashInfer part
is dropped and only the driver check and loop timing are kept.

## 4. Method

1. **Pinned FlashInfer.** `fetch_flashinfer.sh` makes a shallow clone of tag `v0.7.5.post1`
   (commit `61f84d72101563f78f51598dc4d9d82c24197055`). We use only `include/`.
2. **One test file** (`s1_flashinfer.cu`). It calls the same C++ templates that FlashInfer's own
   `csrc/batch_decode.cu` and `csrc/batch_prefill_paged.cuh` call, minus the Python wrappers:
   - decode: `DecodePlan` then `BatchDecodeWithPagedKVCacheDispatched` (CUDA-core kernel);
   - prefill: `PrefillPlan` then `BatchPrefillWithPagedKVCacheDispatched`, causal mask
     (tensor-core FA2 kernel; sm_75 has FP16 tensor cores).
3. **Paged KV layout** NHD `[pages, page_size, kv_heads, head_dim]`, FP16, page table in CSR form
   (`indptr`, `indices`, `last_page_len`). Pages are shuffled so the table is really indirect.
   This is the layout ADR-0016 plans for.
4. **CPU reference** in FP32 on the same FP16-rounded inputs. Causal mask is bottom-right
   aligned (query i of q queries over n keys sees keys 0 .. n - q + i).
5. **Cases** (12): 7 decode, 5 prefill. Shapes from real models: Llama-3-8B (32/8 heads, d128),
   Llama-3.2-1B (32/8, d64), TinyLlama (32/4, d64), plain MHA, Qwen2.5-0.5B (14/2, group 7),
   page size 1, an 8,192-token context (split-KV path), a ragged prefill batch, and a chunked
   prefill (128 new tokens on a 1,024-token prefix). Full list in the
   [spike README](../../spikes/s1-flashinfer-t4/README.md#cases).
6. **Decode timing.** 100 calls after 10 warm-ups, plan made once, CUDA events. Reported as
   GB/s of K+V read and as % of the bandwidth the device reports.
7. **Environment.** `env_report.sh` prints GPU, driver, highest CUDA version the driver supports,
   and nvcc. `run_on_gpu.sh` does everything in one go and saves a log.

## 5. Pass / fail

| # | Check | Pass when | Where |
|---|---|---|---|
| P1 | Headers compile without a GPU | `nvcc -arch=sm_75` builds the test with only FlashInfer `include/` and the CUDA toolkit (no Python, no TVM-FFI) | Here: CUDA devel container or the pip-wheel toolchain (7.1) |
| P2 | Driver recorded | `nvidia-smi` driver and CUDA version on Kaggle **and** Colab T4 written in section 8 | Kaggle, Colab |
| P3 | Builds on the T4 | `make` succeeds on Kaggle with the preinstalled nvcc | Kaggle |
| P4 | Decode correct | Every decode case `PASS`: all outputs within `1e-2 + 1e-2 * |ref|`, no NaN | Kaggle |
| P5 | Prefill correct | Every prefill case `PASS` with the same tolerance | Kaggle |
| P6 | Clean memory | compute-sanitizer memcheck reports 0 errors | Kaggle (if the tool exists) |

The GQA7 (Qwen2.5-0.5B) decode case is **expected to be rejected** by FlashInfer's dispatch
(`DISPATCH_GQA_GROUP_SIZE` in v0.7.5.post1 has only groups 1, 2, 3, 4, 6, 8, 16). A clean
rejection prints `OK`, does not count as a failure, and goes in the support table.

The GQA7 *prefill* case is a normal case. If it is the **only** failing case, record P5 as
"pass except group 7" and note in 8.6 that Qwen2.5-0.5B prefill needs our own kernel. The
binary still prints `RESULT: FAIL`, so read the per-case lines, not only the last line.

Outcome rules:

| Result | Meaning |
|---|---|
| **S1 passes** | P1-P5 pass. FlashInfer is a library option per op on the T4 (D10). P6 failing or missing is recorded, not a fail |
| **S1 partly passes** | Decode passes, prefill fails (or the other way). The passing op is a library option; the other uses our own kernel |
| **S1 fails** | P1 or P3 fails (needs Python, TVM-FFI or a JIT step), or P4 and P5 both give wrong numbers on sm_75 |
| Driver part | Driver >= 580: CUDA 13 is the T4 package. Driver < 580: CUDA 12.x is the T4 package (NFR-SC34); try `cuda-compat` once, do not depend on it |
| Loop part (RK-27) | Rebuild + rerun under about 10 minutes: Kaggle is fine for kernel work. Over that: plan a cheap rental for kernel-heavy weeks |

Tolerance: FP16 output has about 3 decimal digits. Inputs are the same on both sides, so only
summation order, the FP16 output rounding and the fast exp differ. `1e-2` absolute plus relative
still catches a wrong page, head, mask or group mapping, which give errors near 1.

## 6. Hardware

| Hardware | Cost | Used for |
|---|---|---|
| Dev laptop (8-core/16-thread AVX2 (Ryzen 7 7735HS), ~14 GB RAM, no GPU) + Docker or the pip-wheel toolchain | Free | P1 |
| Kaggle T4 (sm_75, 16 GB, 320 GB/s) | Free (about 30 GPU-h/week) | P2-P6, loop time |
| Colab T4 | Free | P2 only |
| RunPod or Vast RTX 3090 / L4 | About $0.22-0.40/h | Only if Kaggle gives a P100 or no nvcc |

## 7. How to run

### 7.1 Local, no GPU (P1)

```bash
cd ~/tinyserve/spikes/s1-flashinfer-t4
./fetch_flashinfer.sh                              # pinned clone, about 1.2 GB
./compile_in_docker.sh nvidia/cuda:12.9.1-devel-ubuntu22.04
# optional, also CUDA 13:
./compile_in_docker.sh nvidia/cuda:13.0.2-devel-ubuntu24.04
```

If the image pull fails or Docker is not there, use the pip-wheel toolchain instead (no root,
about 300 MB, cached in `~/.cache/ulie-s1-toolchain`). This is what was run on 2026-11-27:

```bash
cd ~/tinyserve/spikes/s1-flashinfer-t4
./compile_with_wheels.sh                     # sm_75
ARCHS="75 80 89" ./compile_with_wheels.sh    # more archs
```

### 7.2 Kaggle T4 (P2-P6)

The repo is private, so upload the spike folder as a private Kaggle dataset (without
`third_party/`, which the notebook fetches itself).

1. On the laptop:
   `cd ~/tinyserve/spikes && zip -r s1.zip s1-flashinfer-t4 -x 's1-flashinfer-t4/third_party/*' -x 's1-flashinfer-t4/build/*'`
2. Kaggle → Datasets → New dataset → upload `s1.zip`, name it `ulie-s1`, private.
3. New notebook. Settings: Accelerator **GPU T4 x2** (not P100), **Internet on**. Add data → `ulie-s1`.
4. Cells:

```python
!nvidia-smi
!nvcc --version | tail -2; which compute-sanitizer cmake
!ls /kaggle/input/ulie-s1
```

```python
!rm -rf /kaggle/working/s1 && cp -r /kaggle/input/ulie-s1/s1-flashinfer-t4 /kaggle/working/s1
%cd /kaggle/working/s1
!chmod +x *.sh && bash run_on_gpu.sh
```

```python
!cat results/*.log     # copy all of it into section 8
```

5. Note the wall-clock time from "Save version / start session" to the first result line. That
   is the cold loop for RK-27.
6. Optional, about 5 minutes, answers RK-13 directly instead of from the driver number: build
   and run a **CUDA 13** binary on the same T4 with the pip-wheel toolchain.

```python
!pip install -q uv && bash compile_with_wheels.sh 2>&1 | tail -25
```

   Read the last lines. `RESULT: PASS` (or `FAIL` with case lines) means a CUDA 13 build runs on
   this driver. `cudaErrorInsufficientDriver ... exit=2` means it does not. Write the answer in
   the "CUDA 13 OK?" column of 8.2.

If the folder under `/kaggle/input/` has another name, use the one `ls` shows.

### 7.3 Colab T4 (P2 only)

Runtime → Change runtime type → T4 GPU. One cell:

```python
!nvidia-smi; nvcc --version | tail -2; ls /usr/local | grep -i cuda
```

Optional: run the full spike there too, with the same steps as 7.2 (upload `s1.zip`, unzip,
`bash run_on_gpu.sh`).

### 7.4 Rented GPU (fallback)

RunPod or Vast, any template with `nvcc` (for example `nvidia/cuda:12.9.1-devel-ubuntu22.04`):

```bash
git clone <repo> ulie && cd ulie/spikes/s1-flashinfer-t4   # or scp the folder
ARCHS=86 bash run_on_gpu.sh     # 86 = RTX 3090, 89 = L4 / 4090, 75 = T4
```

## 8. Results

### 8.1 Local compile check (P1)

Run on the dev laptop, **2026-11-27** (no GPU, no system C++ compiler).

**Route.** The Docker route (`compile_in_docker.sh`) did not finish: pulling
`nvidia/cuda:12.9.1-devel-ubuntu22.04` failed three times on the home network
("network is unreachable" / "connection timed out" to the image CDN, about 2 MB/s when it worked).
So P1 ran with `compile_with_wheels.sh`: NVIDIA's CUDA 13.5 pip wheels (nvcc, cicc, ptxas,
headers, cudart) plus clang 22 from the `ziglang` wheel as the host compiler. One shim was needed:
zig's glibc headers declare C23 math functions (`sinpi`, `rsqrt`, ...) that clash with CUDA's
`crt/math_functions.h`. The shim hides only those. No Python is used by the test itself.

| Check | Toolchain | Result |
|---|---|---|
| Compile-only, `-arch sm_75`, FlashInfer `include/` + CUDA toolkit only | nvcc 13.5.37, clang 22.1.8 | **PASS.** 0 errors, 0 warnings, 25 s, 11.3 MB object |
| Compile-only, sm_75 + sm_80 + sm_89 | same | **PASS.** 58 s, 27.3 MB object |
| Link to a binary (static cudart) | same | **PASS.** 24-39 s, 16.3 MB binary with `sm_75.cubin` (SASS only, no PTX). One harmless linker warning: the wheel has no `lib/stubs` folder |
| Kernels inside the binary (cuobjdump) | same | 28 `BatchDecodeWithPagedKVCacheKernel`, 20 `BatchPrefillWithPagedKVCacheKernel`, 4 `PersistentVariableLengthMergeStatesKernel` |
| Register spills on sm_75 (`-Xptxas -v`) | same | All decode and merge kernels: **0 spills**. 7 of the 20 prefill variants spill (16 to 368 bytes stored, 20 to 372 bytes loaded). Watch prefill speed on the T4 |
| Run the binary here | no GPU | Clean failure as expected: `cudaErrorInsufficientDriver`, exit 2 |
| Docker compile, CUDA 12.9 image | - | **Not run** (image pull failed). CUDA 12.x compile is still unchecked; Kaggle's own nvcc covers it in 7.2 |

**P1: PASS** (CUDA 13.5 toolchain). FlashInfer's paged decode and paged prefill templates build
from plain C++ with only headers. No TVM-FFI, no Python, no JIT step.

Notes:
- CUDA 13.x still compiles for sm_75, so a CUDA 13 build *can* target the T4. Whether it *runs*
  there depends on the driver (P2, RK-13).
- This is a compile check only. It says nothing about correct numbers or speed on sm_75 (P4-P5).
- Bonus for RK-27: the wheel toolchain (about 300 MB, no root, no Docker) gives a local
  "does it compile" loop of about 25 s for this file.
- Re-checked by an independent review run on 2026-11-27 with the same cached toolchain: same
  object size, same kernel counts, same spill numbers, sm_75+80+89 in 58 s (27.3 MB), same clean
  no-GPU failure.

### 8.2 Driver (P2)

| Platform | Date | GPU | Driver | Highest CUDA (driver) | nvcc | CUDA 13 OK? |
|---|---|---|---|---|---|---|
| Kaggle | Not yet run | | | | | |
| Colab | Not yet run | | | | | |

### 8.3 FlashInfer correctness on the T4 (P3-P6)

| Case | Kernel | Result | Max abs error |
|---|---|---|---|
| All 12 cases | decode / prefill | Not yet run | |
| compute-sanitizer memcheck | - | Not yet run | |

### 8.4 Decode speed on the T4

| Shape | us / call | GB/s | % of peak |
|---|---|---|---|
| Llama3-8B b=32 kv=1024 | Not yet run | | |
| Llama3-8B b=32 kv=4096 | Not yet run | | |
| Llama3.2-1B b=64 kv=2048 | Not yet run | | |
| Llama3-8B b=1 kv=4096 | Not yet run | | |

### 8.5 Loop time on Kaggle (RK-27)

| Step | Seconds |
|---|---|
| Session start to first cell output | Not yet run |
| Fetch FlashInfer | Not yet run |
| Cold build (sm_75) | Not yet run |
| Touch, rebuild, rerun | Not yet run |

### 8.6 Per-op support table (fill after the run)

| Op | sm_75 (T4) | Notes |
|---|---|---|
| Paged decode, group 1/4/8, d64/d128 | Not yet run | |
| Paged decode, group 7 (Qwen2.5-0.5B) | Not yet run | Expected: rejected by dispatch |
| Paged prefill, causal, ragged, chunked | Not yet run | |
| Paged prefill, group 7 | Not yet run | |

## 9. Decision it feeds

| Outcome | Change |
|---|---|
| Pass | D10 stands: FlashInfer is a library option per op on NVIDIA, behind the attention backend interface, pinned at v0.7.5.post1. FR-G11 stays in M3 (E3.3). NFR-P11 reports FlashInfer prefill MFU |
| Partial | Only the passing op is wired to FlashInfer. Record the gap per op in this table |
| Fail | Own paged decode and own simple prefill are the NVIDIA default (already Must). FR-G11 dropped from M3. FlashInfer only on sm_80+ rentals, if at all. Gap reported honestly (D10, RK-25 contingency) |
| Driver < 580 | NFR-SC34: CUDA 12.x package is primary for the T4; CUDA 13 only on rented cards. Record in decisions.md |
| Loop > 10 min | RK-27 contingency: budget a cheap rental (RTX 3090 about $0.22/h community, $0.50 Secure) for kernel-heavy weeks |

Also feeds the M2 GPU work (E2.1, needs the driver answer) and the Phase 0b gate in
[plan/milestones.md](../design-history/milestones.md).

Not covered here (from the older S1 wording in risks.md): the Rust tokenizer shim inside the loop
project and Modal timing. The shim is spike S4 or the first M1 ticket; Modal is only tried if the
Kaggle loop is too slow.
