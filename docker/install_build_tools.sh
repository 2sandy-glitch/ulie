#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# install_build_tools.sh: what the build stages of the runtime images need on Ubuntu 24.04 (run as
# root inside `docker build`): compiler, Ninja, OpenBLAS headers, and the same pinned CMake and Rust
# as the developer image (Dockerfile.build), each checked by SHA-256.
set -euo pipefail

CMAKE_VERSION=4.2.3
CMAKE_SHA256_X86_64=5bb505d5e0cca0480a330f7f27ccf52c2b8b5214c5bba97df08899f5ef650c23
CMAKE_SHA256_AARCH64=e529c75f18f27ba27c52b329efe7b1f98dc32ccc0c6d193c7ab343f888962672
RUSTUP_VERSION=1.29.3
RUSTUP_SHA256_X86_64=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55
RUSTUP_SHA256_AARCH64=9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282
RUST_TOOLCHAIN=1.100.1

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
  binutils ca-certificates curl g++ gcc libopenblas-dev make ninja-build
rm -rf /var/lib/apt/lists/*

arch="$(uname -m)"
case "${arch}" in
  x86_64) cmake_sha="${CMAKE_SHA256_X86_64}" rustup_sha="${RUSTUP_SHA256_X86_64}" ;;
  aarch64) cmake_sha="${CMAKE_SHA256_AARCH64}" rustup_sha="${RUSTUP_SHA256_AARCH64}" ;;
  *) echo "unsupported architecture: ${arch}" >&2; exit 1 ;;
esac

tarball="cmake-${CMAKE_VERSION}-linux-${arch}.tar.gz"
curl -fsSL --retry 3 -o "/tmp/${tarball}" \
  "https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/${tarball}"
echo "${cmake_sha}  /tmp/${tarball}" | sha256sum -c -
tar -xzf "/tmp/${tarball}" -C /opt
ln -s "/opt/cmake-${CMAKE_VERSION}-linux-${arch}/bin/cmake" /usr/local/bin/cmake

curl -fsSL --retry 3 -o /tmp/rustup-init \
  "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/${arch}-unknown-linux-gnu/rustup-init"
echo "${rustup_sha}  /tmp/rustup-init" | sha256sum -c -
chmod +x /tmp/rustup-init
RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo /tmp/rustup-init -y --no-modify-path \
  --profile minimal --default-toolchain "${RUST_TOOLCHAIN}"
rm -f "/tmp/${tarball}" /tmp/rustup-init
