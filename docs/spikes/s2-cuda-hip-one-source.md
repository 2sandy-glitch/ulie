# Spike S2: one kernel source for CUDA and HIP

| Field | Value |
|---|---|
| Status | Built. P1 and P2 passed locally on 2026-11-27. P3/P4 not run (image pulls failed on a slow link). P5/P6 need a GPU |
| Owner | Project owner |
| Written | 2026-11-25 |
| Code | [spikes/s2-cuda-hip-one-source/](../../spikes/s2-cuda-hip-one-source/README.md) |
| Feeds | [D12](../decisions.md), [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md), NFR-SC30 in [nfr.md](../nfr.md) |

## 1. Question

Can one kernel source, written with a few simple rules, build and give correct results on both
NVIDIA (CUDA) and AMD (HIP)? We test two kernels that the engine will own: RMSNorm and paged
decode attention.

## 2. Why (the risk)

D12 says "CUDA first, HIP-portable from day one; compile-only ROCm CI early; AMD MI300X runs at
milestones" ([decisions.md](../decisions.md)). That plan rests on three beliefs that nobody has
checked for this project:

| Belief | Evidence today | What goes wrong if it is false |
|---|---|---|
| A small vendor header is enough to build CUDA kernels with HIP | llama.cpp does it with `vendors/hip.h` ([llama-cpp](../research/engines/llama-cpp.md), S6) | Every kernel needs a second copy. AMD support slips or is dropped |
| A ROCm container can compile for AMD GPUs on a machine with no AMD GPU | "Believed to work but is unverified" ([nfr.md](../nfr.md), toolchain table) | The compile-only CI job (NFR-SC30, from M2) cannot exist. Portability rot is found only on paid MI300X time |
| Kernels written without warp-size-32 habits give the same numbers on wave64 (MI300X) and wave32 | Research names warp size 32 vs 64 as the main trap ([hardware-and-accelerators](../research/domains/hardware-and-accelerators.md), option C) | Silent wrong output on AMD, found late at $2.39/h |

Risk IDs in [risks.md](../risks.md):

| Risk | How S2 touches it |
|---|---|
| **RK-16** Own kernels fail at edge shapes, or HIP portability rots | Main risk. Edge shapes (context 1, block edges, odd hidden size, head_dim 64/128, GQA) plus the hipcc build |
| **RK-14** FP16 overflow on the T4 | The fp16 RMSNorm slice uses an input whose sum of squares overflows fp16; the kernel must stay finite (fp32 accumulation) |
| RK-27 GPU dev loop is slow (no local GPU) | Side note only: the Kaggle steps in 7.2 are a first taste of the loop. K2 measures it properly |

S2 does **not** measure owner pace (RK-05): the code was agent-written (RK-31).

The risk in one line: **the AMD half of the "hardware agnostic" goal costs far more than planned,
or fails silently, because CUDA-only habits creep into the kernels before anyone builds for AMD.**
This spike is cheap now and expensive later.

## 3. Time-box

| Part | Budget |
|---|---|
| Code (header, 2 kernels, CPU reference, test, lint) | 1 day |
| Local compile checks in containers | 0.5 day |
| Kaggle T4 run | 1 hour |
| MI300X run (optional) | 1 hour of rental, ≈ $2.39 + setup time, so budget $5 |

If the HIP compile cannot be made to work in 1 extra day, stop and record FAIL.

## 4. Method

1. **One vendor header** (`vendor.h`). It is the only file that includes CUDA or HIP headers. Under
   HIP it renames `cuda*` runtime calls to `hip*` and maps the warp shuffle. This copies the
   llama.cpp pattern ([llama-cpp](../research/engines/llama-cpp.md), recommendation for R4).
2. **Portability rules** for `kernels.cuh`, checked by `lint.sh`:
   - no inline PTX or GCN assembly;
   - no raw `__shfl*_sync` and no `0xffffffff` lane masks;
   - no literal 32 as a lane count. Kernels are templated on warp size `W`; the host reads
     `warpSize` from the device and picks `W = 32` or `W = 64` (the "capability flags, not GPU
     names" rule from [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md));
   - fp16 only through `__half`, `__half2float`, `__float2half`, which both vendors provide.
3. **Three kernels** (two ideas):
   - RMSNorm fp32, one block per row, block reduction through warp shuffles;
   - RMSNorm fp16 in/out with fp32 accumulation (the T4 path, RK-14). It runs as a small
     vertical slice: a safetensors file (shaped like Qwen2.5-0.5B layer 0 `input_layernorm`,
     hidden 896) is written, read back by a tiny loader (`safetensors.h`), run on the GPU and
     checked against a CPU twin. Row 0 has |x| up to 300, so x*x overflows fp16. `--model FILE`
     swaps in a real model's weight;
   - paged decode attention: fp16 K/V in `[blocks, block_size, kv_heads, head_dim]`, a block table
     per sequence, GQA (q heads share kv heads), one block per (head, sequence).
4. **CPU reference** (`ref.h`) in double precision. `cpu_check.cpp` first proves the paged reference
   equals plain contiguous attention, so a GPU PASS means something.
5. **Test cases** (`test_main.cu`):
   - fp16 RMSNorm slice, 4 rows x 896 (overflow row, tiny row, 2 normal rows);
   - RMSNorm fp32, hidden sizes 896, 1024, 4096 and an odd 1000;
   - attention with head_dim 64 and 128, GQA 16/8 and 32/4, block sizes 16 and 32, context
     lengths 1, 16, 17 (block edge), 515, 1000 and 2048, shuffled block tables.
6. **Build targets.** CUDA: sm_75, sm_80, sm_86, sm_89 + PTX. HIP: gfx942 (MI300X, wave64), gfx90a
   (MI200, wave64), gfx1100 (RDNA3, wave32), gfx1201 (RDNA4, wave32). Building wave32 and wave64
   targets in one pass catches warp-size assumptions at compile time.

## 5. Pass / fail

| # | Check | Pass when | Where it runs |
|---|---|---|---|
| P1 | Lint | `lint.sh` exits 0 | Here |
| P2 | CPU reference self-check | `cpu_check` prints `RESULT: PASS`: paged vs contiguous max abs error < 1e-6; context 1 gives V[0]; fp16 bit conversions exact; hand-made safetensors file reads back; slice row 0 overflows an fp16 accumulator (inf) but the fp32 twin stays finite | Here (any C++17 compiler; a throwaway Alpine container works) |
| P3 | CUDA compile | `nvcc` builds sm_75/80/86/89 + PTX with no errors | Here, CUDA container |
| P4 | HIP compile, no AMD GPU | `hipcc` builds gfx942/90a/1100/1201 with no errors, and **no file other than `vendor.h` differs** between the two builds | Here, ROCm container |
| P5 | CUDA run on T4 | `RESULT: PASS`: fp16 slice all finite and err/allowed ≤ 1 (allowed = 2e-3·\|ref\| + 1e-3); RMSNorm fp32 max abs error ≤ 1e-4; attention ≤ 1e-3; every case | Kaggle T4 |
| P6 | HIP run on MI300X (optional) | Same thresholds as P5, with `warp=64` printed | RunPod MI300X |

**S2 passes** when P1–P5 pass. P6 is optional for this spike; without it, the wave64 *runtime*
risk stays open and moves to the M5 MI300X run (NFR-SC30).

**S2 fails** when P4 needs kernel changes that cannot be hidden in `vendor.h`, or P5 or P6 gives
wrong numbers that come from a portability rule (not a plain bug).

Thresholds: inputs are identical (the CPU sees the same fp16-rounded K/V), so the only differences
are fp32 summation order and `__expf`. Real errors should be near 1e-6; 1e-3 leaves wide room
while still catching a wrong lane, wrong block or wrong head.

## 6. Hardware

| Hardware | Cost | Used for |
|---|---|---|
| Dev laptop (8-core/16-thread AVX2 (Ryzen 7 7735HS), ~14 GB RAM, no GPU) + Docker | Free | P1–P4 |
| Kaggle T4 (sm_75) | Free | P5 |
| RunPod MI300X (gfx942) | $2.39/h ([recommended-stack](../research/recommended-stack.md)) | P6, optional |

## 7. How to run

### 7.1 Local (no GPU)

```bash
cd spikes/s2-cuda-hip-one-source
make lint
# P2 with no compiler on the host: a small Alpine container (about 150 MB of packages)
docker run --rm -v "$PWD":/s2 -w /s2 alpine:3.22 \
  sh -c 'apk add -q g++ make bash && make cpu-check; rc=$?; rm -rf build; exit $rc'
make docker-cuda-compile     # P3: pulls nvidia/cuda:13.5.0-devel-ubuntu24.04 (~4.7 GB compressed); also runs cpu-check
make docker-hip-compile      # P4: pulls rocm/dev-ubuntu-24.04:10.2.0-full (~9.0 GB compressed)
```

The two big images need a fast, stable link. At about 250 KB/s (measured here on 2026-11-27)
they take hours, so use 7.1b instead.

### 7.1b P3 and P4 in GitHub Actions (free, no local download)

This is the fallback named in [milestones.md](../design-history/milestones.md) section 4. Put this file at
`.github/workflows/s2-compile.yml`, push it, and read the two job logs. It also tests the future
NFR-SC30 compile-only job.

Two traps this version avoids (found in review, 2026-11-27):

- **Disk.** The ROCm image is 9.0 GB compressed (Docker Hub, 2026-11-27) and much larger
  unpacked. A free runner has about 14 GB free (RK-16), so a `container:` job would die with
  "no space left on device" before any step runs. The jobs free disk first, then use `docker run`.
- **Tools.** Neither image is promised to ship `make`; the step installs it only if missing.

```yaml
name: s2-compile
on:
  workflow_dispatch:
  push:
    paths: ['spikes/s2-cuda-hip-one-source/**', '.github/workflows/s2-compile.yml']
jobs:
  compile:
    runs-on: ubuntu-24.04
    strategy:
      fail-fast: false
      matrix:
        include:
          - name: cuda   # P3
            image: nvidia/cuda:13.5.0-devel-ubuntu24.04
            cmd: nvcc --version | tail -2 && make cuda-compile && make cpu-check
          - name: hip    # P4
            image: rocm/dev-ubuntu-24.04:10.2.0-full
            cmd: hipcc --version | head -3 && make hip-compile
    name: ${{ matrix.name }}
    steps:
      - uses: actions/checkout@v4   # pin by SHA in the real repo (NFR rule)
      - name: Free disk
        run: |
          sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL
          docker system prune -af
          df -h /
      - name: Compile in the vendor container
        run: |
          docker run --rm -v "$PWD/spikes/s2-cuda-hip-one-source":/s2 -w /s2 ${{ matrix.image }} bash -c \
            'command -v make >/dev/null || (apt-get update -qq && apt-get install -y -qq make g++ >/dev/null); ${{ matrix.cmd }}'
```

Pass for P3/P4 = the job is green and the log ends with `cuda-compile: OK ...` or
`hip-compile: OK ...`. For P4's "no file other than `vendor.h` differs" rule: both jobs build
the same `test_main.cu` and `kernels.cuh` from the same commit, so a pass with no edits proves it.
If a fix is needed, `git diff` must show changes only in `vendor.h`.

If the HIP job still runs out of disk, record that (it is RK-16's trigger) and use the RK-16
contingency: run `make docker-hip-compile` on the laptop on a fast link, or in a rented ROCm pod.

If P4 fails inside `__shfl_xor` (newer ROCm may deprecate the non-`_sync` shuffles; not checked),
the fix belongs in `vendor.h` only, for example a `__shfl_xor_sync` with a 64-bit mask. That
still counts as a P4 pass under the rule above.

### 7.1c P3 on the laptop with pip wheels (about 170 MB, not yet tried end to end)

The CUDA compiler also ships as pip wheels, so P3 does not need the 4.7 GB image. Checked
2026-11-27: `nvidia-cuda-nvcc`, `nvidia-cuda-runtime`, `nvidia-cuda-crt` and `nvidia-nvvm` 13.5.37
plus `nvidia-cuda-cccl` exist on PyPI, download in about 2 minutes here, and unpack to a normal
`nvidia/cu13/{bin,include,lib,nvvm}` tree with `nvcc`, `cicc`, `ptxas` and `libcudart_static.a`.
The compile itself was **not** run during review. The laptop has no host C++ compiler, so nvcc
needs a glibc container with g++:

```bash
python3 -m venv /tmp/cu && /tmp/cu/bin/pip install -q nvidia-cuda-nvcc==13.5.37 \
  nvidia-cuda-runtime==13.5.37 nvidia-cuda-crt==13.5.37 nvidia-nvvm==13.5.37 nvidia-cuda-cccl
CU=$(echo /tmp/cu/lib/python3*/site-packages/nvidia/cu13)
cd spikes/s2-cuda-hip-one-source
docker run --rm -v "$PWD":/s2 -v "$CU":/cuda:ro -w /s2 -e PATH=/cuda/bin:/usr/bin:/bin \
  debian:trixie-slim bash -c 'apt-get update -qq && apt-get install -y -qq g++ make >/dev/null \
  && nvcc --version | tail -2 && make cuda-compile; rc=$?; rm -rf build; exit $rc'
```

If this passes, record it as P3 with the nvcc version line. It does not help P4 (no such wheels
for hipcc).

### 7.2 Kaggle T4 (P5)

The repo is private, so upload the spike folder as a private Kaggle dataset.

1. On the laptop: `cd spikes && zip -r s2.zip s2-cuda-hip-one-source -x '*/build/*'`.
2. Kaggle → Datasets → New dataset → upload `s2.zip`, name it `ulie-s2`, keep it private.
3. New notebook. Settings: Accelerator **GPU T4 x2** (not P100), Internet on. Add data → `ulie-s2`.
4. Cells:

```python
!nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv
!nvcc --version | tail -2
!ls /kaggle/input/ulie-s2
```

```python
!rm -rf /kaggle/working/s2 && cp -r /kaggle/input/ulie-s2/s2-cuda-hip-one-source /kaggle/working/s2
%cd /kaggle/working/s2
!make lint && make cpu-check CXX=g++
!make cuda CUDA_ARCHS=75 && ./build/s2_cuda; echo "exit=$?"
```

```python
# Also covers P3 if 7.1b was not run (Kaggle's own nvcc; record its version)
!make cuda-compile
```

5. Copy the whole output of the last two cells into section 8, with the date. Also record the driver
   and CUDA versions (spike S1 needs them too).

If the folder path under `/kaggle/input/` differs, use the one `ls` shows.

### 7.3 RunPod MI300X (P6, optional)

1. RunPod → Secure Cloud → 1x MI300X → a ROCm template (for example the official ROCm PyTorch
   image). Note the ROCm version in the template name.
2. Copy the folder over: `scp -P <port> -r spikes/s2-cuda-hip-one-source root@<host>:/root/s2`.
3. On the pod:

```bash
cd /root/s2
rocm-smi --showproductname; hipcc --version | head -3
make lint && make cpu-check
make hip HIP_ARCHS=gfx942 && ./build/s2_hip; echo "exit=$?"
```

4. Copy the output into section 8. **Stop the pod** right away.

## 8. Results

| # | Check | Date | Result | Evidence |
|---|---|---|---|---|
| P1 | Lint | 2026-11-27 | **PASS** | Log 8.1 |
| P2 | CPU reference self-check | 2026-11-27 | **PASS** | Log 8.1 (g++ 15.2.0, Alpine container) |
| P3 | CUDA compile | 2026-11-27 | **Not yet run.** Pull of `nvidia/cuda:13.5.0-devel-ubuntu24.04` failed: `network is unreachable` after about 25 min at ~250 KB/s. Tag exists (checked with `docker manifest inspect`) | Log 8.2. Next: 7.1b, 7.1c (pip wheels) or 7.2 (Kaggle has nvcc) |
| P4 | HIP compile | 2026-11-27 | **Not yet run.** Same pull failure for `rocm/dev-ubuntu-24.04:10.2.0-full`. Tag exists | Log 8.2. Next: 7.1b |
| P5 | CUDA run on T4 | — | **Not yet run** (needs Kaggle T4) | — |
| P6 | HIP run on MI300X | — | **Not yet run** (optional; needs rented MI300X) | — |

**S2 verdict so far: open.** The CPU half is proven. Nothing about CUDA or HIP is proven yet.

### 8.1 Local log, 2026-11-27 (laptop, no GPU)

```text
$ bash lint.sh
lint: PASS (no CUDA-only habits found in: cpu_check.cpp fixture.h half_host.h kernels.cuh ref.h safetensors.h test_main.cu)

$ docker run --rm -v "$PWD":/s2 -w /s2 --entrypoint sh postgres:17.12-alpine \
    -c 'apk add -q --no-cache g++ make bash && g++ --version | head -1 && make cpu-check'
g++ (Alpine 15.2.0) 15.2.0
c++ -O2 -std=c++17 -Wall -Wextra -o build/cpu_check cpu_check.cpp
./build/cpu_check
rmsnorm_ref hand case        max_abs_err=0.000e+00  PASS
paged_ref vs contiguous ctx=1    max_abs_err=0.000e+00  PASS
paged_ref vs contiguous ctx=17   max_abs_err=0.000e+00  PASS
paged_ref vs contiguous ctx=515  max_abs_err=0.000e+00  PASS
ctx=1 output equals V[0]     max_abs_err=0.000e+00  PASS
fp16/bf16 bit conversions    PASS
safetensors hand-made file   PASS
slice fixture rows=4 hidden=896  row0 sumsq fp16-acc=inf fp32-acc=2.699e+07
rmsnorm_f16_ref finite=yes  mean(x_norm^2) row0=1.0000 row2=1.0000   PASS
RESULT: PASS
```

Notes:

- The host has no C++ compiler, so P2 ran in an Alpine image that was already on the machine
  (any image with `apk` works; `alpine:3.22` is the clean choice). No compiler warnings with
  `-Wall -Wextra`.
- The slice line shows the RK-14 trap is real in the test data: an fp16 accumulator reaches
  `inf` on row 0, while fp32 accumulation gives 2.7e7 and a correct, finite norm.
- P2 does not touch `kernels.cuh`: it checks the references the GPU test is judged against,
  not the kernels. The kernels' warp maths is first tested by P5.
- A zero error for paged vs contiguous is expected: both use the same double-precision maths
  on the same values; only the addressing differs.

### 8.2 Container pull log, 2026-11-26/27

```text
$ docker manifest inspect nvidia/cuda:13.5.0-devel-ubuntu24.04   -> exists
$ docker manifest inspect rocm/dev-ubuntu-24.04:10.2.0-full      -> exists
$ docker pull -q rocm/dev-ubuntu-24.04:10.2.0-full
failed to copy: read tcp [...]:41068->[...]:443: read: network is unreachable
$ docker pull -q nvidia/cuda:13.5.0-devel-ubuntu24.04
failed to copy: read tcp [...]:34024->[...]:443: read: network is unreachable
```

Measured download speed right after: about 250 KB/s. Neither image was saved.

## 9. Decision it feeds

| Outcome | Decision |
|---|---|
| P1–P5 pass (P6 pass or not run) | Keep D12 as written. Copy `vendor.h` and `lint.sh` rules into `src/backends/` at M2. Add the ROCm compile-only CI job from M2 (NFR-SC30), using the container and flags from this spike |
| P4 fails for a reason `vendor.h` cannot hide | Re-open D12: AMD moves from "portable from day one" to a later port with its own kernel files, and NFR-SC30's M2 compile job is dropped or changed |
| P4 passes only with an AMD GPU present | Compile-only CI is not possible. AMD checks happen only on rented time; raise the AMD budget |
| P6 fails on wave64 only | Keep D12, but add a wave64 test target to every kernel PR and a cheap AMD run before M5 |
