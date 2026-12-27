#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# test_image.sh IMAGE [MODEL_DIR] [docker run arguments]: checks a runtime image (ST5).
#   docker/test_image.sh ulie:cpu
#   docker/test_image.sh ulie:cpu ~/models/tiny
#   docker/test_image.sh ulie:cuda ~/models/tiny --gpus all -e ULIE_DEVICE=cuda:0
# Always: runs as non-root, holds no model weights, every library is found, `ulie --version` and
# `ulie doctor` work. Then it serves the fake engine (and MODEL_DIR when given) read-only and without
# capabilities, waits for the container's own health check, runs scripts/smoke_test.sh and the official
# openai SDK test, and stops the container with SIGTERM, which must exit 0.
# SDK_PYTHON: a Python with tools/sdk-test/requirements.txt (default: the `make sdk-venv` one).
# Removes only the containers it started.
set -euo pipefail
image="${1:?usage: test_image.sh IMAGE [MODEL_DIR] [docker run arguments]}"
model="${2:-}"
shift $(($# > 1 ? 2 : 1))
extra=("$@")
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python="${SDK_PYTHON:-${root}/tools/sdk-test/.venv/bin/python}"

fail() { echo "FAIL $*" >&2; exit 1; }
container=""
trap '[[ -z "${container}" ]] || docker rm -f "${container}" >/dev/null' EXIT

uid="$(docker run --rm --entrypoint id "${image}" -u)"
[[ "${uid}" != 0 ]] || fail "the container runs as root"
echo "ok   non-root, uid ${uid}"

weights="$(docker run --rm --user 0 --entrypoint find "${image}" / -xdev \
  \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.pt' -o -name '*.pth' -o -name '*.onnx' \) -print)"
[[ -z "${weights}" ]] || fail "model files in the image: ${weights}"
echo "ok   no model weights"

missing="$(docker run --rm --entrypoint ldd "${image}" /usr/local/bin/ulie | grep 'not found' || true)"
[[ -z "${missing}" ]] || fail "missing libraries: ${missing}"
docker run --rm "${image}" --version | head -1
docker run --rm "${extra[@]}" "${image}" doctor
echo "ok   libraries, --version, doctor"

serve() { # serve NAME [docker run arguments] -- [ulie serve arguments]
  local name="$1" options=() key="test-$RANDOM$RANDOM$RANDOM" state=starting url code
  shift
  while [[ $# -gt 0 && "$1" != "--" ]]; do options+=("$1"); shift; done
  shift
  container="$(ULIE_API_KEY="${key}" docker run -d --read-only --cap-drop ALL \
    --security-opt no-new-privileges -p 127.0.0.1::8000 -e ULIE_API_KEY \
    --health-interval 2s "${options[@]}" "${image}" serve "$@")"
  for _ in $(seq 1 300); do
    state="$(docker inspect -f '{{.State.Status}} {{.State.Health.Status}}' "${container}")"
    [[ "${state}" == "running starting" ]] || break
    sleep 1
  done
  [[ "${state}" == "running healthy" ]] ||
    { docker logs "${container}" >&2; fail "${name}: the server is '${state}'"; }
  echo "ok   ${name}: healthy"
  url="http://$(docker port "${container}" 8000/tcp | head -1)"
  ULIE_API_KEY="${key}" "${root}/scripts/smoke_test.sh" "${url}"
  ULIE_API_KEY="${key}" "${python}" "${root}/tools/sdk-test/run_sdk_test.py" --base-url "${url}/v1"
  docker stop -t 40 "${container}" >/dev/null
  code="$(docker inspect -f '{{.State.ExitCode}}' "${container}")"
  [[ "${code}" == 0 ]] || fail "${name}: exit code ${code} after SIGTERM"
  docker rm "${container}" >/dev/null
  container=""
  echo "ok   ${name}: SDK test passed, SIGTERM exits 0"
}

serve "fake engine" -- --fake-engine
if [[ -n "${model}" ]]; then
  # A Hugging Face snapshot folder links into its cache, so its files are resolved one by one.
  mounts=()
  for file in "${model}"/*; do
    [[ ! -f "${file}" ]] || mounts+=(-v "$(realpath "${file}"):/models/$(basename "${file}"):ro")
  done
  serve "model" "${mounts[@]}" "${extra[@]}" --
fi
echo "PASS ${image}"
