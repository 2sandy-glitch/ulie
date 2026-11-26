#!/usr/bin/env bash
# One-shot S1 run on a machine with an NVIDIA GPU and nvcc (Kaggle T4, Colab T4, RunPod pod).
# Writes everything to results/<date>-<host>.log. Paste that log into docs/spikes/s1-flashinfer-t4.md.
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p results
LOG="results/$(date -u +%Y-%m-%dT%H%MZ)-${KAGGLE_KERNEL_RUN_TYPE:+kaggle}${COLAB_RELEASE_TAG:+colab}$(hostname | cut -c1-12).log"
exec > >(tee "$LOG") 2>&1
ARCHS="${ARCHS:-75}"

echo "### 1. environment (driver, CUDA, GPU)"
bash ./env_report.sh
which compute-sanitizer cmake nvcc || true

echo; echo "### 2. fetch FlashInfer (pinned)"
t0=$(date +%s); bash ./fetch_flashinfer.sh; echo "fetch_seconds=$(( $(date +%s) - t0 ))"

echo; echo "### 3. cold build (Makefile, ARCHS=$ARCHS)"
make -s clean
t0=$(date +%s); make -s ARCHS="$ARCHS"; rc=$?; echo "cold_build_seconds=$(( $(date +%s) - t0 )) rc=$rc"
[ $rc -eq 0 ] || { echo "RESULT: FAIL (build)"; exit 1; }

echo; echo "### 4. run: correctness grid + decode timing"
t0=$(date +%s); ./s1_flashinfer; run_rc=$?; echo "run_seconds=$(( $(date +%s) - t0 )) rc=$run_rc"

echo; echo "### 5. compute-sanitizer memcheck (correctness only)"
if command -v compute-sanitizer >/dev/null; then
  compute-sanitizer --tool memcheck --error-exitcode 9 ./s1_flashinfer --no-timing | tail -15
  echo "sanitizer_rc=${PIPESTATUS[0]}"
else echo "compute-sanitizer not found"; fi

echo; echo "### 6. edit-build-run loop (touch the source, rebuild, rerun without timing)"
touch s1_flashinfer.cu
t0=$(date +%s); make -s ARCHS="$ARCHS" && ./s1_flashinfer --no-timing >/dev/null; lrc=$?
echo "loop_seconds=$(( $(date +%s) - t0 )) rc=$lrc"

if command -v cmake >/dev/null; then
  echo; echo "### 7. CMake build (same source)"
  cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" >/dev/null && cmake --build build -j >/dev/null \
    && ./build/s1_flashinfer --no-timing | tail -1
fi
echo; echo "log: $LOG"
exit $run_rc
