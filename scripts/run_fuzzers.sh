#!/usr/bin/env bash
# run_fuzzers.sh: short libFuzzer runs of every target in tests/fuzz/ (task T32). CI's fuzz job and
# a local run use this same script.
# Owner: Santhosh. Last updated: 2026-12-29.
#
# Each target starts from a copy of its seed corpus (tests/fuzz/corpus/<name>/, so new inputs are
# not written into the repository), uses its dictionary when there is one
# (tests/fuzz/<name>.dict), and runs with value profiling, which steers the fuzzer towards the
# boundary values that comparisons test (without it, a "< 1000" check is almost never hit).
# A crash, timeout or out-of-memory stops the target; its input is kept in ARTIFACTS and the
# script exits 1 after the other targets have run. Exits 0 when every target finished clean.
#
# Usage: scripts/run_fuzzers.sh BUILD_DIR [SECONDS_PER_TARGET] [ARTIFACTS]
#   BUILD_DIR  a build configured with -DULIE_BUILD_FUZZERS=ON (Clang)
#   SECONDS    per target, default 60
#   ARTIFACTS  where crash inputs and logs go, default BUILD_DIR/fuzz-artifacts
set -u
root=$(cd "$(dirname "$0")/.." && pwd)
build=${1:?usage: run_fuzzers.sh BUILD_DIR [SECONDS] [ARTIFACTS]}
seconds=${2:-60}
artifacts=${3:-$build/fuzz-artifacts}
targets="safetensors kv_ops model_config request_json chat_template gguf gguf_diff gguf_model"

mkdir -p "$artifacts"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
failed=0
for t in $targets; do
  bin="$build/tests/fuzz/${t}_fuzz"
  if [ ! -x "$bin" ]; then
    echo "run_fuzzers: $bin is missing (build with -DULIE_BUILD_FUZZERS=ON)" >&2
    failed=1
    continue
  fi
  input="$t"
  [ "$t" = gguf_diff ] && input=gguf  # both GGUF targets read whole files: same seeds, same words
  corpus="$work/$t"
  mkdir -p "$corpus"
  if [ -d "$root/tests/fuzz/corpus/$input" ]; then
    cp -R "$root/tests/fuzz/corpus/$input/." "$corpus/"
  fi
  args=(-max_total_time="$seconds" -timeout=10 -rss_limit_mb=2048 -use_value_profile=1
        -print_final_stats=1 -artifact_prefix="$artifacts/$t-")
  if [ -f "$root/tests/fuzz/$input.dict" ]; then
    args+=(-dict="$root/tests/fuzz/$input.dict")
  fi
  echo "== $t (${seconds}s)"
  if "$bin" "${args[@]}" "$corpus" > "$artifacts/$t.log" 2>&1; then
    grep -E "^stat::(number_of_executed_units|peak_rss_mb)" "$artifacts/$t.log"
  else
    echo "run_fuzzers: $t FAILED; input and log in $artifacts/" >&2
    grep -E "ERROR|SUMMARY|Test unit written" "$artifacts/$t.log" >&2
    failed=1
  fi
done
exit "$failed"
