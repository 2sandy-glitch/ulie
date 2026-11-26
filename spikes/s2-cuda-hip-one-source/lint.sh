#!/usr/bin/env bash
# lint.sh: grep for CUDA-only habits that break the HIP build or wave64.
# Only vendor.h may name vendor-specific intrinsics. Exit 1 on any hit.
set -u
cd "$(dirname "$0")"
files=$(ls kernels.cuh test_main.cu ref.h half_host.h safetensors.h fixture.h cpu_check.cpp)
fail=0
check() {  # pattern, reason
  if grep -nE "$1" $files; then echo "LINT FAIL: $2"; fail=1; fi
}
check 'asm[[:space:]]*(\(|volatile)'          'inline assembly (PTX/GCN) in shared kernel code'
check '__shfl[a-z_]*\('                       'raw shuffle; use ULIE_SHFL_XOR from vendor.h'
check '0xffffffff'                            'hard-coded 32-lane mask'
check '__(ballot|any|all|match_[a-z]+|activemask|syncwarp|reduce_[a-z]+)(_sync)?[[:space:]]*\(' 'warp vote/sync intrinsic; wrap it in vendor.h first'
check '\bwarpSize\b[^;]*[<>=]'                'device-side warpSize logic; template on W instead'
check '%[[:space:]]*32\b|/[[:space:]]*32\b'   'literal 32 used as a lane count'
check '#include[[:space:]]*<(cuda|hip)'       'vendor header outside vendor.h'
[ $fail -eq 0 ] && echo "lint: PASS (no CUDA-only habits found in: $files)"
exit $fail
