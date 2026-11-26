#!/usr/bin/env bash
# Compile-only check on a machine with no GPU and no CUDA toolkit: build inside NVIDIA's
# CUDA devel images. Proves the headers compile for sm_75; it does NOT run anything.
set -euo pipefail
cd "$(dirname "$0")"
./fetch_flashinfer.sh
for img in "${@:-nvidia/cuda:12.9.1-devel-ubuntu22.04 nvidia/cuda:13.0.2-devel-ubuntu24.04}"; do
  for i in $img; do
    echo "=== $i  ARCHS=${ARCHS:-75}"
    docker run --rm -u "$(id -u):$(id -g)" -v "$PWD":/w -w /w "$i" \
      bash -c "nvcc --version | tail -2 | head -1 && time make -s compile-only ARCHS='${ARCHS:-75}' && ls -l s1_flashinfer.o && rm -f s1_flashinfer.o"
  done
done
