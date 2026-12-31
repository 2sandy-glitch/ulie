#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Feature on/off check of `ulie serve` for a version gate (T69).

Starts the server once per configuration: the defaults, then each v0.2 feature on its own switched
to its other value. Every configuration answers the same prompts (short, long, equal prefixes)
greedily, first one by one, then all at once. It passes when:

  * the texts of the two rounds are equal (batching does not change an answer),
  * the texts equal those of the defaults (int8 KV changes the numbers, so there the script only
    counts equal answers),
  * n = 3 gives three times the single greedy answer, or 400 when max-n is 1,
  * logprobs come with every token and leave the text alone, or give 400 when they are off,
  * the server exits with 0 after SIGTERM.

GPU answers may differ between batch sizes in the last bits, so a near-tie can flip a token there.
Such a case is still a failure here; the message gives the gap between the two best tokens at the
first difference, in nats, so a near-tie can be told from a bug.
Standard library only.

  python3 feature_matrix.py --ulie build/cpu/apps/ulie/ulie --model DIR --json out.json
  python3 feature_matrix.py --ulie build/cuda/apps/ulie/ulie --model DIR --device cuda:0
"""

import argparse
import concurrent.futures
import json
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

COMMON = {
    "prefix-caching off": ["--prefix-caching", "off"],
    "chunked-prefill off": ["--chunked-prefill", "off"],
    "n > 1 off": ["--max-n", "1"],
    "logprobs off": ["--logprobs", "off"],
    "admission control off": ["--admission-kv-percent", "0"],
}
GPU_ONLY = {
    "decode graphs off": ["--decode-graphs", "off"],
    "split-KV off": ["--split-kv-chunk", "0"],
    "int8 KV on": ["--gpu-kv-dtype", "int8"],
    "int8 KV on, graphs and split-KV off": [
        "--gpu-kv-dtype", "int8", "--decode-graphs", "off", "--split-kv-chunk", "0"],
}  # fmt: skip


def prompts(long_words: int) -> list[str]:
    shared = "The library opens at nine and closes at six. Visitors keep their voices low. " * 6
    return [
        "The capital of France is",
        "Write one sentence about the sea.",
        "1, 2, 3, 4, 5,",
        shared + "Question: when does the library open?",
        shared + "Question: when does the library close?",
        "def add(a, b):\n    return",
        " ".join(f"item{i}" for i in range(long_words)) + "\nThe last item was",
    ]


def post(url: str, body: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        url + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=900) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def wait_ready(url: str, process: subprocess.Popen, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end and process.poll() is None:
        try:
            urllib.request.urlopen(url + "/ready", timeout=2)
            return True
        except OSError:
            time.sleep(0.2)
    return False


def check(url: str, flags: list[str], asked: list[str], max_tokens: int, base: list[str] | None) -> dict:
    """Runs every request against one server; returns the texts and a list of problems."""
    bad: list[str] = []

    def text(prompt: str) -> str:
        code, r = post(url, {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0})
        return r["choices"][0]["text"] if code == 200 else f"HTTP {code}: {r}"

    def gap(prompt: str, a: str, b: str) -> str:
        """The gap between the two best tokens where the texts first differ."""
        code, r = post(url, {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "logprobs": 2})
        if code != 200:
            return "gap unknown"
        done = ""
        lp = r["choices"][0]["logprobs"]
        for token, top in zip(lp["tokens"], lp["top_logprobs"]):
            done += token
            if not (a.startswith(done) and b.startswith(done)):
                best = sorted(top.values(), reverse=True)
                return f"gap {best[0] - best[1]:.4f} nats at {token!r}" if len(best) > 1 else "gap unknown"
        return "gap unknown"

    alone = [text(p) for p in asked]
    bad += [f"prompt {i}: {t}" for i, t in enumerate(alone) if t.startswith("HTTP ")]
    with concurrent.futures.ThreadPoolExecutor(len(asked)) as pool:
        together = list(pool.map(text, asked))
    bad += [f"prompt {i}: {gap(asked[i], a, b)}; together {b!r}, alone {a!r}" for i, (a, b) in enumerate(zip(alone, together)) if a != b]
    equal = sum(a == b for a, b in zip(alone, base)) if base is not None else len(alone)
    if base is not None and equal != len(alone) and "int8" not in flags:
        bad += [f"prompt {i}: {gap(asked[i], a, b)}; {a!r}, defaults {b!r}" for i, (a, b) in enumerate(zip(alone, base)) if a != b]

    body = {"prompt": asked[3], "max_tokens": max_tokens, "temperature": 0}
    code, r = post(url, body | {"n": 3})
    if "--max-n" in flags:
        if code != 400:
            bad.append(f"n = 3 with max-n 1: HTTP {code}, want 400")
    elif code != 200 or [c["text"] for c in r["choices"]] != [alone[3]] * 3:
        bad.append(f"n = 3: HTTP {code}, {r}")

    code, r = post(url, body | {"logprobs": 2})
    if "--logprobs" in flags:
        if code != 400:
            bad.append(f"logprobs when off: HTTP {code}, want 400")
    elif code != 200:
        bad.append(f"logprobs: HTTP {code}, {r}")
    else:
        got = r["choices"][0]["logprobs"]
        # Entries cover the returned text: the end token has none.
        want = r["usage"]["completion_tokens"] - (r["choices"][0]["finish_reason"] == "stop")
        if r["choices"][0]["text"] != alone[3] or len(got["token_logprobs"]) != want:
            bad.append(f"logprobs: {len(got['token_logprobs'])} entries, want {want}; {r}")
    return {"texts": alone, "equal_to_defaults": equal, "problems": bad}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ulie", required=True, help="the ulie binary")
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--port", type=int, default=18190)
    p.add_argument("--max-tokens", type=int, default=24)
    p.add_argument("--long-words", type=int, default=150, help="size of the long prompt")
    p.add_argument("--kv-cache-mib", type=int, default=512)
    p.add_argument("--start-seconds", type=float, default=300)
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="more flags for every run")
    p.add_argument("--json", help="write the numbers to this file")
    args = p.parse_args()

    configs = {"defaults": []} | COMMON | (GPU_ONLY if args.device != "cpu" else {})
    url = f"http://127.0.0.1:{args.port}"
    asked = prompts(args.long_words)
    out: dict[str, dict] = {}
    base = None
    for name, flags in configs.items():
        command = [args.ulie, "--device", args.device, "--host", "127.0.0.1", "--port", str(args.port),
                   "--model", args.model, "--kv-cache-mib", str(args.kv_cache_mib), *args.extra, *flags, "serve"]  # fmt: skip
        with tempfile.TemporaryFile("w+") as log:
            process = subprocess.Popen(command, stdout=log, stderr=log)
            try:
                if wait_ready(url, process, args.start_seconds):
                    result = check(url, flags, asked, args.max_tokens, base)
                else:
                    result = {"texts": [], "equal_to_defaults": 0, "problems": ["the server did not start"]}
            finally:
                if process.poll() is None:
                    process.send_signal(signal.SIGTERM)
                code = process.wait(120)
            if code != 0:
                result["problems"].append(f"exit code {code}")
            if result["problems"]:
                log.seek(0)
                result["log_tail"] = log.read()[-3000:]
        base = result["texts"] if base is None else base
        out[name] = result
        print(f"{'FAIL' if result['problems'] else 'ok  '} {name}: {result['equal_to_defaults']} of "
              f"{len(asked)} answers equal the defaults", flush=True)  # fmt: skip
        for problem in result["problems"]:
            print(f"     {problem[:300]}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
            f.write("\n")
    failed = [n for n, r in out.items() if r["problems"]]
    print(f"{len(out) - len(failed)} of {len(out)} configurations passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
