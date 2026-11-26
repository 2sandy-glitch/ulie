#!/usr/bin/env bash
# Fetch FlashInfer's C++ headers at a pinned tag. No submodules and no Python package needed:
# the attention headers used here depend only on the CUDA toolkit.
set -euo pipefail
TAG="${FLASHINFER_TAG:-v0.7.5.post1}"   # commit 61f84d72101563f78f51598dc4d9d82c24197055
DEST="${1:-third_party/flashinfer}"
if [ -d "$DEST/include/flashinfer" ]; then
  echo "FlashInfer already at $DEST ($(cat "$DEST/version.txt" 2>/dev/null))"; exit 0
fi
mkdir -p "$(dirname "$DEST")"
git clone --quiet --depth 1 --branch "$TAG" -c advice.detachedHead=false \
  https://github.com/flashinfer-ai/flashinfer "$DEST"
echo "FlashInfer $(cat "$DEST/version.txt") at commit $(git -C "$DEST" rev-parse HEAD)"
