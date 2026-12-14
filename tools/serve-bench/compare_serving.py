#!/usr/bin/env python3
"""Measure an OpenAI-compatible server: one user, then N users at once.

Works against `ulie serve`, vLLM or any server with /v1/models and streaming
/v1/chat/completions. Standard library only, so the same client measures every
engine. Speed counts streamed content pieces (one token each on ULIE and vLLM).

    python3 compare_serving.py --url http://127.0.0.1:8100 --name ulie-fp32
"""
import argparse
import json
import statistics
import threading
import time
import urllib.request

PROMPT = ("Write a detailed, long story about a robot who learns to paint "
          "in a small village. Describe every day.")


def model_id(url):
    with urllib.request.urlopen(url + "/v1/models") as r:
        return json.load(r)["data"][0]["id"]


def one_request(url, model, max_tokens, out):
    body = json.dumps({"model": model,
                       "messages": [{"role": "user", "content": PROMPT}],
                       "max_tokens": max_tokens, "temperature": 0,
                       "stream": True}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    start = time.time()
    first = None
    pieces = 0
    with urllib.request.urlopen(req) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            choices = json.loads(line[5:]).get("choices") or []
            if choices and choices[0].get("delta", {}).get("content"):
                pieces += 1
                first = first or time.time()
    end = time.time()
    out.append({"tokens": pieces, "ttft_ms": (first - start) * 1000,
                "decode_tok_s": (pieces - 1) / (end - first),
                "total_s": end - start})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--users", type=int, default=8)
    p.add_argument("--json", help="write results to this file")
    a = p.parse_args()
    model = model_id(a.url)

    one_request(a.url, model, a.max_tokens, [])  # warm-up, not counted
    single = []
    for _ in range(a.runs):
        one_request(a.url, model, a.max_tokens, single)

    many = []
    threads = [threading.Thread(target=one_request,
                                args=(a.url, model, a.max_tokens, many))
               for _ in range(a.users)]
    start = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - start

    res = {"name": a.name, "model": model, "max_tokens": a.max_tokens,
           "single_user": {
               "runs": a.runs,
               "decode_tok_s": round(statistics.median(x["decode_tok_s"] for x in single), 1),
               "ttft_ms": round(statistics.median(x["ttft_ms"] for x in single))},
           "concurrent": {
               "users": a.users,
               "total_tok_s": round(sum(x["tokens"] for x in many) / wall, 1),
               "per_user_tok_s": round(statistics.median(x["decode_tok_s"] for x in many), 1),
               "ttft_p50_ms": round(statistics.median(x["ttft_ms"] for x in many))}}
    print(f"{a.name} 1-user: decode_tok_s={res['single_user']['decode_tok_s']} "
          f"ttft_ms={res['single_user']['ttft_ms']}")
    print(f"{a.name} {a.users}-users: total_tok_s={res['concurrent']['total_tok_s']} "
          f"per_user_tok_s={res['concurrent']['per_user_tok_s']} "
          f"ttft_p50_ms={res['concurrent']['ttft_p50_ms']}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
