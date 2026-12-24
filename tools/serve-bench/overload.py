#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Overload check for an OpenAI-compatible server (T40): more clients than it can hold.

Every client sends requests back to back, without waiting for Retry-After, for --seconds. The run
passes when every answer is a full 200 (the asked number of tokens) or a 503 with Retry-After, both
kinds happened, the server still answers afterwards, and the 503s equal the growth of
ulie_request_rejected_total. Standard library only.

  python3 overload.py --url http://127.0.0.1:8190 --clients 200 --seconds 60 --json out.json
"""

import argparse
import json
import re
import statistics
import threading
import time
import urllib.error
import urllib.request


def post(url: str, body: dict) -> tuple[int, dict, dict]:
    request = urllib.request.Request(
        url + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as r:
            return r.status, dict(r.headers), json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), json.loads(e.read() or b"{}")


def rejected(url: str) -> dict[str, int]:
    text = urllib.request.urlopen(url + "/metrics", timeout=60).read().decode()
    found = re.findall(r'^ulie_request_rejected_total\{.*reason="(\w+)".*\} (\d+)$', text, re.M)
    return {reason: int(value) for reason, value in found}


def percentile(values: list[float], q: float) -> float | None:
    return sorted(values)[min(len(values) - 1, int(q * len(values)))] if values else None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="server address without /v1")
    p.add_argument("--clients", type=int, default=200)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--prompt-words", type=int, default=100)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--pause", type=float, default=0.2, help="seconds a client waits after a 503")
    p.add_argument("--json", help="write the numbers to this file")
    args = p.parse_args()

    before = rejected(args.url)
    lock = threading.Lock()
    served: list[float] = []
    refused: list[float] = []
    retry_after: list[int] = []
    bad: list[str] = []
    end = time.monotonic() + args.seconds

    def client(number: int) -> None:
        turn = 0
        while time.monotonic() < end:
            turn += 1
            prompt = f"Client {number}, turn {turn}. " + "word " * args.prompt_words
            start = time.monotonic()
            try:
                status, headers, body = post(
                    args.url, {"prompt": prompt, "max_tokens": args.max_tokens}
                )
            except Exception as e:  # noqa: BLE001 - any lost answer is a failure of the run
                with lock:
                    bad.append(f"{type(e).__name__}: {e}")
                return
            took = time.monotonic() - start
            with lock:
                if status == 200 and body["choices"][0]["finish_reason"] in ("stop", "length"):
                    served.append(took)
                elif status == 503 and int(headers.get("Retry-After", 0)) >= 1:
                    refused.append(took)
                    retry_after.append(int(headers["Retry-After"]))
                else:
                    bad.append(f"status {status}: {body}")
            if status == 503:
                time.sleep(args.pause)

    threads = [threading.Thread(target=client, args=(i,)) for i in range(args.clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    after = rejected(args.url)
    counted = {reason: after[reason] - before.get(reason, 0) for reason in after}
    alive, _, _ = post(args.url, {"prompt": "hello", "max_tokens": 4})
    result = {
        "clients": args.clients,
        "seconds": args.seconds,
        "max_tokens": args.max_tokens,
        "served": len(served),
        "refused_503": len(refused),
        "bad": bad[:10],
        "bad_count": len(bad),
        "rejected_metric": counted,
        "served_latency_s": {"median": statistics.median(served) if served else None,
                             "p99": percentile(served, 0.99)},
        "refusal_latency_s": {"median": statistics.median(refused) if refused else None,
                              "p99": percentile(refused, 0.99)},
        "retry_after_s": {"min": min(retry_after, default=None), "max": max(retry_after, default=None)},
        "answers_after": alive == 200,
    }
    ok = not bad and served and refused and alive == 200 and sum(counted.values()) == len(refused)
    result["passed"] = bool(ok)
    print(json.dumps(result, indent=1))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
            f.write("\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
