#!/usr/bin/env bash
# check_gpu_kernel_rules.sh: warp rules for GPU sources (D31, task T22).
# Owner: Santhosh. Last updated: 2026-12-09.
#
# GPU code in src/backends/cuda/ must not read the warp size at run time (the warpSize built-in;
# the host field prop.warpSize that T19 checks is fine), call warp
# intrinsics directly (__shfl*, __ballot*, __activemask) or spell a 32-lane mask (0xffffffff):
# these go through gpu_compat.h, which is written once for wave32 and wave64. gpu_compat.h and
# vendor.h are the only exceptions. Prints each offending file:line and exits 1; 0 when clean.
#
# Usage: scripts/check_gpu_kernel_rules.sh [ROOT]   (ROOT defaults to the repository top)
set -u
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
dir="$root/src/backends/cuda"
[ -d "$dir" ] || { echo "check_gpu_kernel_rules: no $dir" >&2; exit 2; }
pattern='(^|[^.[:alnum:]_])warpSize|__shfl|__ballot|__activemask|0x[fF]{8}[uU]?\b'
found=0
while IFS= read -r -d '' f; do
  case "$(basename "$f")" in gpu_compat.h | vendor.h) continue ;; esac
  # Comments are skipped: only code lines count.
  if out=$(grep -nE "$pattern" "$f" | grep -vE '^[0-9]+:[[:space:]]*//'); then
    while IFS= read -r line; do
      echo "${f#"$root"/}:$line"
    done <<< "$out"
    found=1
  fi
done < <(find "$dir" -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.cpp' \) -print0)
if [ "$found" -ne 0 ]; then
  echo "GPU kernel rules (D31): use gpu_compat.h for warp size, shuffles, ballots and lane masks." >&2
  exit 1
fi
echo "GPU kernel rules (D31): OK"
