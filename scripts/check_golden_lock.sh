#!/usr/bin/env bash
# check_golden_lock.sh: golden lock guard (D27, task T05).
# Owner: Santhosh. Last updated: 2026-12-01.
#
# Everything under tests/golden/ (fixtures, tolerance tables, the README) is changed only by
# Santhosh. This check lists changed paths under tests/golden/ and exits 1 unless
# GOLDEN_APPROVED=1 is set (CI sets it only when the PR has the `golden-approved` label; the
# pre-commit hook sets it only when Santhosh exports ULIE_GOLDEN_OK=1).
#
# Usage:
#   scripts/check_golden_lock.sh [BASE]        changes in BASE...HEAD plus staged, unstaged and
#                                              new files. BASE: argument, else $GOLDEN_BASE, else
#                                              origin/main, else main
#   scripts/check_golden_lock.sh --staged      staged changes only (pre-commit hook)
#   scripts/check_golden_lock.sh --files P...  an explicit list of changed paths (tests)
#
# Exit codes: 0 no locked change (or approved), 1 locked change without approval, 2 usage or
# environment error. Runs with bash on Linux, macOS and Git Bash on Windows.

set -u
set -o pipefail

LOCKED_PREFIX=tests/golden/

usage() {
  sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
}

mode=base
base=
files=()
while [ $# -gt 0 ]; do
  case "$1" in
    --staged) mode=staged ;;
    --files)
      mode=files
      shift
      files=("$@")
      break
      ;;
    -h | --help) usage ;;
    -*)
      echo "check_golden_lock: unknown argument '$1'" >&2
      usage
      ;;
    *) base=$1 ;;
  esac
  shift
done

changed=()
if [ "$mode" = files ]; then
  changed=("${files[@]+"${files[@]}"}")
else
  top=$(git rev-parse --show-toplevel 2>/dev/null) || {
    echo "check_golden_lock: not inside a git work tree (use --files)" >&2
    exit 2
  }
  cd "$top" || exit 2
  # --no-renames: a file moved into or out of tests/golden/ shows both paths.
  if [ "$mode" = staged ]; then
    sources=("git diff --cached --name-only --no-renames -z")
  else
    if [ -z "$base" ]; then base=${GOLDEN_BASE:-}; fi
    if [ -z "$base" ]; then
      if git rev-parse -q --verify origin/main >/dev/null; then
        base=origin/main
      elif git rev-parse -q --verify main >/dev/null; then
        base=main
      else
        echo "check_golden_lock: no base ref (origin/main, main); pass one or set GOLDEN_BASE" >&2
        exit 2
      fi
    fi
    if ! git rev-parse -q --verify "$base^{commit}" >/dev/null; then
      echo "check_golden_lock: base '$base' is not a commit (fetch it, or use fetch-depth: 0 in CI)" >&2
      exit 2
    fi
    if ! git merge-base "$base" HEAD >/dev/null; then
      echo "check_golden_lock: '$base' and HEAD share no history (shallow clone?)" >&2
      exit 2
    fi
    echo "Golden lock (D27): comparing $base...HEAD plus local changes"
    sources=(
      "git diff --name-only --no-renames -z $base...HEAD"
      "git diff --cached --name-only --no-renames -z"
      "git diff --name-only --no-renames -z"
      "git ls-files -z --others --exclude-standard -- $LOCKED_PREFIX"
    )
  fi
  for cmd in "${sources[@]}"; do
    # Word splitting of $cmd is intended: refs and the fixed prefix have no spaces.
    out=$($cmd | tr '\0' '\n') || {
      echo "check_golden_lock: '$cmd' failed" >&2
      exit 2
    }
    while IFS= read -r p; do
      [ -n "$p" ] && changed+=("$p")
    done <<<"$out"
  done
fi

locked=()
for p in "${changed[@]+"${changed[@]}"}"; do
  p=${p#./}
  case "$p" in
    "$LOCKED_PREFIX"*) locked+=("$p") ;;
  esac
done

if [ "${#locked[@]}" -eq 0 ]; then
  echo "Golden lock (D27): OK (no changes under $LOCKED_PREFIX)"
  exit 0
fi

# One line per path, duplicates removed (a path can be both committed and staged).
list=$(printf '%s\n' "${locked[@]}" | sort -u)
if [ "${GOLDEN_APPROVED:-0}" = "1" ]; then
  echo "Golden lock (D27): changes under $LOCKED_PREFIX approved by Santhosh (GOLDEN_APPROVED=1):"
  printf '%s\n' "$list" | sed 's/^/  /'
  exit 0
fi

{
  echo "Golden lock (D27): FAILED. These paths under $LOCKED_PREFIX are locked; only Santhosh changes them:"
  printf '%s\n' "$list" | sed 's/^/  /'
  echo "An agent or contributor may propose a golden change in an issue or PR; it never makes one."
  echo "Santhosh: approve with the 'golden-approved' PR label (CI) or ULIE_GOLDEN_OK=1 (local hook)."
} >&2
if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
  echo "::error::Changes under $LOCKED_PREFIX without the golden-approved label (D27). See the list above."
fi
exit 1
