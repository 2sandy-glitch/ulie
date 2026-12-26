#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# smoke_test.sh URL: quick checks of a running ULIE (or other OpenAI-compatible) server with curl:
# /health, /ready, /v1/models and one 16-token chat completion. The key comes from ULIE_API_KEY.
#   scripts/smoke_test.sh http://127.0.0.1:8000
set -euo pipefail
url="${1:?usage: smoke_test.sh URL}"
url="${url%/}"

get() { # get PATH [curl arguments]
  local path="$1"
  shift
  # The header goes through stdin, so the key never shows in the process list.
  printf 'Authorization: Bearer %s' "${ULIE_API_KEY:-none}" |
    curl -fsS --max-time 120 -H @- "$@" "${url}${path}" ||
    { echo "FAIL ${path}" >&2; exit 1; }
}

get /health >/dev/null && echo "ok   /health"
get /ready >/dev/null && echo "ok   /ready"
models="$(get /v1/models)"
[[ "${models}" == *'"object":"list"'* ]] || { echo "FAIL /v1/models: ${models}" >&2; exit 1; }
echo "ok   /v1/models"
answer="$(get /v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":16}')"
[[ "${answer}" == *'"finish_reason":"'* ]] || { echo "FAIL chat: ${answer}" >&2; exit 1; }
echo "ok   /v1/chat/completions"
