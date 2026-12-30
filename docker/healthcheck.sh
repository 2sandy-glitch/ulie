#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# healthcheck.sh: exit 0 when `ulie serve` in this container answers GET /ready with 200. Plain bash,
# so the image needs no HTTP client. Uses ULIE_PORT; set that variable, not --port, to move the port.
set -u
exec 3<>"/dev/tcp/127.0.0.1/${ULIE_PORT:-8000}" || exit 1
printf 'GET /ready HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n' >&3
IFS= read -r -t 5 status <&3 || exit 1
[[ "${status}" == "HTTP/1.1 200 "* ]]
