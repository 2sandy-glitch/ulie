#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# setup_runtime.sh: the common part of the runtime images (run as root inside `docker build`): the
# shared libraries `ulie` needs on every backend, a fixed non-root user, and the empty mount point
# for models. Extra apt packages can be given as arguments.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends libopenblas0 libstdc++6 "$@"
rm -rf /var/lib/apt/lists/*
groupadd -g 10001 ulie
useradd -u 10001 -g 10001 -M -d /nonexistent -s /usr/sbin/nologin ulie
install -d -m 0755 /models
