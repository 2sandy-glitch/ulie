#!/usr/bin/env bash
# guard_case.sh: one ctest case for the T05 guard scripts (label "guards").
# Owner: Santhosh. Last updated: 2026-12-01.
#
# Usage: guard_case.sh <scripts-dir> <case>
# Each case builds what it needs in a fresh temporary folder, runs one guard script and checks
# its exit code. The repo itself is never touched; the temporary folder is always removed.

set -u
scripts=$1
case_name=$2
work=$(mktemp -d "${TMPDIR:-/tmp}/ulie-guards.XXXXXX") || exit 1
trap 'rm -rf "$work"' EXIT

# expect <code> <command...>: run the command, fail unless it exits with <code>.
expect() {
  local want=$1
  shift
  "$@"
  local got=$?
  if [ "$got" -ne "$want" ]; then
    echo "FAIL [$case_name]: expected exit $want, got $got from: $*" >&2
    exit 1
  fi
  echo "PASS [$case_name]: exit $got as expected"
}

vendor() { bash "$scripts/check_vendor_isolation.sh" "$@"; }

case "$case_name" in
  vendor_planted_cuda_include_fails)
    mkdir -p "$work/src/core"
    printf '#include <cstdint>\n#include <cuda_runtime.h>\nint f();\n' >"$work/src/core/bad.cpp"
    expect 1 vendor --root "$work"
    ;;
  vendor_planted_hip_include_fails)
    mkdir -p "$work/include/ulie"
    printf '#pragma once\n  #  include "hip/hip_runtime.h"\n' >"$work/include/ulie/bad.h"
    expect 1 vendor --root "$work"
    ;;
  vendor_include_in_backends_passes)
    mkdir -p "$work/src/backends/cuda" "$work/src/core"
    printf '#include <cuda_runtime.h>\n#include <cublasLt.h>\n' >"$work/src/backends/cuda/ok.cu"
    printf '#include <cstdint>\n#include "custom_header.h"\n' >"$work/src/core/fine.cpp"
    expect 0 vendor --root "$work"
    ;;
  vendor_spikes_and_third_party_skipped)
    mkdir -p "$work/spikes/s2" "$work/third_party/x"
    printf '#include <cuda_runtime.h>\n' >"$work/spikes/s2/k.cu"
    printf '#include <hipblas/hipblas.h>\n' >"$work/third_party/x/y.h"
    expect 0 vendor --root "$work"
    ;;
  golden_change_without_approval_fails)
    expect 1 env -u GOLDEN_APPROVED bash "$scripts/check_golden_lock.sh" \
      --files tests/golden/x.bin src/a.cpp
    ;;
  golden_change_with_approval_passes)
    expect 0 env GOLDEN_APPROVED=1 bash "$scripts/check_golden_lock.sh" \
      --files tests/golden/x.bin src/a.cpp
    ;;
  golden_no_locked_change_passes)
    expect 0 env -u GOLDEN_APPROVED bash "$scripts/check_golden_lock.sh" \
      --files src/a.cpp tests/unit/core/x_test.cpp tests/goldenish.txt
    ;;
  *)
    echo "guard_case.sh: unknown case '$case_name'" >&2
    exit 2
    ;;
esac
