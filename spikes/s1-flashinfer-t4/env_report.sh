#!/usr/bin/env bash
# Record the GPU, driver and CUDA versions of this machine (Kaggle / Colab / rented pod).
# Answers: can a CUDA 13 build run here (driver >= 580)?
set -u
echo "date (UTC)   : $(date -u +%Y-%m-%dT%H:%MZ)"
echo "host         : $(hostname) ${KAGGLE_KERNEL_RUN_TYPE:+Kaggle ($KAGGLE_KERNEL_RUN_TYPE)}${COLAB_RELEASE_TAG:+Colab ($COLAB_RELEASE_TAG)}"
echo "os           : $(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-unknown}")"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv
  drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  cuda_max=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)
  echo "driver       : $drv  (highest CUDA it supports: $cuda_max)"
  major=${drv%%.*}
  if [ "$major" -ge 580 ]; then echo "CUDA 13 build: YES, driver >= 580";
  else echo "CUDA 13 build: NO, driver < 580 -> ship a CUDA 12.x build (driver >= 525)"; fi
else
  echo "nvidia-smi   : not found (no NVIDIA driver here)"
fi
if command -v nvcc >/dev/null; then echo "nvcc         : $(nvcc --version | tail -2 | head -1)";
else echo "nvcc         : not found"; fi
ls -d /usr/local/cuda*/compat 2>/dev/null | sed 's/^/cuda-compat  : /' || true
ls /usr/local/ | grep -i '^cuda' | sed 's/^/toolkit dir  : /' || true
