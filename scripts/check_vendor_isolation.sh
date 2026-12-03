#!/usr/bin/env bash
# check_vendor_isolation.sh: vendor isolation guard (D31, task T05).
# Owner: Santhosh. Last updated: 2026-12-01.
#
# No C, C++ or CUDA/HIP file outside src/backends/ may include a CUDA, HIP or vendor library
# header (cuda*, cublas*, curand*, nvtx*, nccl*, hip/*, hipblas*, rocblas*, rccl*, roctx*, ...).
# spikes/ (throwaway experiments) and third_party/ (pinned upstream code) are not product code
# and are left out. Prints each offending file:line and exits 1; exits 0 when clean.
#
# Usage:
#   scripts/check_vendor_isolation.sh              tracked + new (not ignored) files of the repo
#   scripts/check_vendor_isolation.sh --staged     staged content only (pre-commit hook)
#   scripts/check_vendor_isolation.sh --root DIR   every source file under DIR, no git (tests)
#
# Exit codes: 0 clean, 1 vendor include found, 2 usage or environment error.
# Runs with bash on Linux, macOS and Git Bash on Windows.

set -u

# Header names (matched case-insensitively right after the opening < or ").
VENDOR_HEADERS='cuda|cu(blas|rand|fft|sparse|solver|dnn|pti|complex)|cub/|thrust/|cutlass|cooperative_groups|nvtx|nvtoolsext|nvrtc|nvml|nccl|hip(/|_|blas|rand|fft|sparse|solver|cub)|roc(blas|prim|rand|fft|sparse|solver|tx|tracer)|rccl|miopen'
PATTERN="^[[:space:]]*#[[:space:]]*include[[:space:]]*[<\"](${VENDOR_HEADERS})"

# C, C++ and CUDA/HIP source and header extensions.
is_source() {
  case "$1" in
    *.h | *.hh | *.hpp | *.hxx | *.inl | *.ipp | *.c | *.cc | *.cpp | *.cxx | *.cu | *.cuh | *.hip) return 0 ;;
    *) return 1 ;;
  esac
}

# Paths (relative to the scanned root) that may hold vendor code or are not product code.
is_excluded() {
  case "$1" in
    src/backends/* | spikes/* | third_party/*) return 0 ;;
    *) return 1 ;;
  esac
}

usage() {
  sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
}

mode=git
root=
while [ $# -gt 0 ]; do
  case "$1" in
    --staged) mode=staged ;;
    --root)
      [ $# -ge 2 ] || usage
      mode=root
      root=$2
      shift
      ;;
    -h | --help) usage ;;
    *)
      echo "check_vendor_isolation: unknown argument '$1'" >&2
      usage
      ;;
  esac
  shift
done

found=0
checked=0

# scan_text <display-path>: reads file content on stdin, prints matches as path:line: text.
scan_text() {
  local hits
  hits=$(grep -niE -e "$PATTERN" || true)
  if [ -n "$hits" ]; then
    printf '%s\n' "$hits" | sed "s|^|$1:|"
    found=1
  fi
}

case "$mode" in
  root)
    if [ ! -d "$root" ]; then
      echo "check_vendor_isolation: --root '$root' is not a directory" >&2
      exit 2
    fi
    cd "$root" || exit 2
    while IFS= read -r -d '' f; do
      f=${f#./}
      is_source "$f" || continue
      is_excluded "$f" && continue
      checked=$((checked + 1))
      scan_text "$f" <"$f"
    done < <(find . \( -name .git -o -path ./build \) -prune -o -type f -print0)
    ;;
  git | staged)
    top=$(git rev-parse --show-toplevel 2>/dev/null) || {
      echo "check_vendor_isolation: not inside a git work tree (use --root DIR)" >&2
      exit 2
    }
    cd "$top" || exit 2
    if [ "$mode" = staged ]; then
      list_cmd=(git diff --cached --name-only -z --diff-filter=ACMR)
    else
      list_cmd=(git ls-files -z --cached --others --exclude-standard)
    fi
    while IFS= read -r -d '' f; do
      is_source "$f" || continue
      is_excluded "$f" && continue
      if [ "$mode" = staged ]; then
        checked=$((checked + 1))
        scan_text "$f" < <(git show ":$f")
      elif [ -f "$f" ]; then
        checked=$((checked + 1))
        scan_text "$f" <"$f"
      fi
    done < <("${list_cmd[@]}")
    ;;
esac

if [ "$found" -ne 0 ]; then
  echo "Vendor isolation (D31): FAILED. CUDA, HIP and vendor headers belong only in src/backends/." >&2
  if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
    echo "::error::Vendor headers included outside src/backends/ (D31). See the lines above."
  fi
  exit 1
fi
echo "Vendor isolation (D31): OK ($checked files checked)"
exit 0
