#!/usr/bin/env python3
"""Measure an OpenAI-compatible server over a grid of prompt sizes and user counts.

Fixes the weak points of compare_serving.py (one fixed prompt, 3 runs, medians only):
- every request gets its own prompt, with a unique opening line, so no request can
  reuse another request's cached prefix;
- several prompt sizes (default ~40, ~1k and ~3.7k tokens) and user counts;
- several repeats per cell, with median, p99 and a 95% bootstrap interval;
- the server's own prompt/completion token counts (stream_options.include_usage);
- optional GPU sampling (nvidia-smi) while the cell runs.

Standard library only, so the same client measures every engine.

    python3 serve_matrix.py --url http://127.0.0.1:8190 --name ulie-fp32 \
        --sizes 40,1000,3700 --users 1,8 --repeats 3 --json out.json
"""
import argparse
import json
import random
import statistics
import subprocess
import threading
import time
import urllib.request

WORDS = ("river stone lantern garden market harbor window morning winter letter "
         "painter village bridge forest teacher engine signal mountain kitchen "
         "station library orchard candle meadow ladder machine island compass "
         "workshop festival courtyard weather journey shadow silver copper").split()


def model_id(url):
    with urllib.request.urlopen(url + "/v1/models", timeout=30) as r:
        return json.load(r)["data"][0]["id"]


def make_prompt(rng, tag, target_tokens):
    """A distinct prompt of roughly target_tokens tokens (about 1.3 tokens per word)."""
    head = f"Request {tag}. "
    n_words = max(0, int(target_tokens / 1.3) - 25)
    body = []
    while len(body) < n_words:
        sentence = rng.sample(WORDS, 8)
        body.append(" ".join(sentence).capitalize() + ".")
        n_words -= 7
    tail = (" Using the notes above as loose inspiration, write a detailed, long story "
            "about a robot who learns to paint in a small village. Describe every day.")
    return head + " ".join(body) + tail


def one_request(url, model, prompt, max_tokens, out, lock):
    body = json.dumps({"model": model,
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0, "stream": True,
                       "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    rec = {"ok": False}
    start = time.monotonic()
    first = None
    pieces = 0
    usage = None
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                chunk = json.loads(line[5:])
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if choices and choices[0].get("delta", {}).get("content"):
                    pieces += 1
                    first = first or time.monotonic()
        end = time.monotonic()
        tokens = (usage or {}).get("completion_tokens") or pieces
        rec = {"ok": first is not None, "tokens": tokens, "pieces": pieces,
               "prompt_tokens": (usage or {}).get("prompt_tokens"),
               "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
               "ttft_ms": (first - start) * 1000 if first else None,
               "decode_tok_s": (tokens - 1) / (end - first) if first and end > first and tokens > 1 else None,
               "total_s": end - start}
    except Exception as e:  # report, never hide
        rec = {"ok": False, "error": repr(e)}
    with lock:
        out.append(rec)


class GpuSampler(threading.Thread):
    """Samples nvidia-smi once a second; quietly does nothing without it."""

    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self.stop = [], threading.Event()

    def run(self):
        q = "--query-gpu=temperature.gpu,utilization.gpu,memory.used,clocks.sm,power.draw"
        while not self.stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", q, "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                vals = [float(v) for v in out.strip().splitlines()[0].split(",")]
                self.rows.append(vals)
            except Exception:
                return
            self.stop.wait(1.0)

    def summary(self):
        if not self.rows:
            return None
        cols = list(zip(*self.rows))
        names = ["temp_c", "util_pct", "mem_mib", "sm_mhz", "power_w"]
        return {n: {"min": min(c), "median": statistics.median(c), "max": max(c)}
                for n, c in zip(names, cols)}


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def ci95_median(xs, rng, n=2000):
    if len(xs) < 2:
        return None
    meds = sorted(statistics.median(rng.choices(xs, k=len(xs))) for _ in range(n))
    return [meds[int(0.025 * n)], meds[int(0.975 * n) - 1]]


def stats(xs, rng):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    r = lambda v: None if v is None else round(v, 2)
    ci = ci95_median(xs, rng)
    return {"n": len(xs), "median": r(statistics.median(xs)), "p99": r(pct(xs, 99)),
            "min": r(min(xs)), "max": r(max(xs)), "ci95_median": ci and [r(ci[0]), r(ci[1])]}


def run_cell(url, model, size, users, repeats, max_tokens, rng, tag_base):
    reqs, walls, totals = [], [], []
    for rep in range(repeats):
        out, lock = [], threading.Lock()
        prompts = [make_prompt(rng, f"{tag_base}-{size}-{users}-{rep}-{u}-{rng.random():.12f}", size)
                   for u in range(users)]
        threads = [threading.Thread(target=one_request, args=(url, model, p, max_tokens, out, lock))
                   for p in prompts]
        start = time.monotonic()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.monotonic() - start
        walls.append(wall)
        totals.append(sum(x.get("tokens", 0) for x in out if x["ok"]) / wall)
        reqs.extend(out)
    return reqs, walls, totals


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--sizes", default="40,1000,3700", help="target prompt tokens, comma list")
    p.add_argument("--users", default="1,8", help="concurrent users, comma list")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="", help="extra text in every prompt's opening line")
    p.add_argument("--no-gpu", action="store_true", help="do not sample nvidia-smi")
    p.add_argument("--json", help="write results to this file")
    a = p.parse_args()

    rng = random.Random(a.seed)
    model = model_id(a.url)
    warm_out = []
    one_request(a.url, model, make_prompt(rng, "warm-up", 200), 32, warm_out, threading.Lock())

    res = {"name": a.name, "model": model, "max_tokens": a.max_tokens, "repeats": a.repeats,
           "seed": a.seed, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cells": []}
    for size in [int(s) for s in a.sizes.split(",")]:
        for users in [int(u) for u in a.users.split(",")]:
            gpu = None if a.no_gpu else GpuSampler()
            if gpu:
                gpu.start()
            reqs, walls, totals = run_cell(a.url, model, size, users, a.repeats, a.max_tokens,
                                           rng, a.tag or a.name)
            if gpu:
                gpu.stop.set()
                gpu.join()
            ok = [x for x in reqs if x["ok"]]
            cell = {"prompt_target": size, "users": users, "requests": len(reqs),
                    "failed": len(reqs) - len(ok),
                    "errors": sorted({x.get("error", "no tokens") for x in reqs if not x["ok"]}),
                    "prompt_tokens": stats([x["prompt_tokens"] for x in ok], rng),
                    "cached_tokens_max": max([x["cached_tokens"] or 0 for x in ok], default=None),
                    "completion_tokens": stats([x["tokens"] for x in ok], rng),
                    "ttft_ms": stats([x["ttft_ms"] for x in ok], rng),
                    "per_user_tok_s": stats([x["decode_tok_s"] for x in ok], rng),
                    "total_tok_s": stats(totals, rng),
                    "wall_s": stats(walls, rng),
                    "gpu": gpu.summary() if gpu else None,
                    "raw": reqs}
            res["cells"].append(cell)
            t, d, s = cell["ttft_ms"] or {}, cell["per_user_tok_s"] or {}, cell["total_tok_s"] or {}
            print(f"{a.name} prompt~{size} users={users}: prompt_tok={(cell['prompt_tokens'] or {}).get('median')} "
                  f"ttft p50={t.get('median')} p99={t.get('p99')} ci={t.get('ci95_median')} ms | "
                  f"per-user {d.get('median')} tok/s | total {s.get('median')} tok/s ci={s.get('ci95_median')} | "
                  f"failed={cell['failed']}", flush=True)
            if a.json:  # write after every cell, so a crash keeps what was measured
                with open(a.json, "w") as f:
                    json.dump(res, f, indent=2)
                    f.write("\n")


if __name__ == "__main__":
    main()
