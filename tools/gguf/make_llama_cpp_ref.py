#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Makes the llama.cpp reference for T44 (issue #42): what llama.cpp itself answers on the pinned
Qwen3-0.6B GGUF files, and how far it disagrees with itself when only its run settings change.

  make     build llama.cpp at the pinned commit (CPU only), then per GGUF file:
           - greedy ids of the golden prompts -> <out>/<manifest>/llama_cpp_greedy.json
           - teacher-forced log-probs of a pinned text -> <work>/ref/<manifest>/base.kld
           - the self-floor: both again under each setting of VARIANTS, compared with the base
           - with --f32-control: both again on the same weights dequantised to F32, which removes
             llama.cpp's 8-bit activations and so shows what float arithmetic alone gives
             (greedy ids -> <out>/<manifest>/llama_cpp_f32_greedy.json)
           Everything measured goes to <out>/report.json.
  compare  two teacher-forced files (REF OTHER): prints the same numbers for any other engine that
           writes llama.cpp's `_logits_` format.

The output is a candidate. Santhosh checks and locks it (D27): this script refuses to write below
tests/golden/. Usage: see README.md.
"""

import argparse
import hashlib
import json
import os
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPO = "https://github.com/ggml-org/llama.cpp"
TAG = "v1.2.0"
COMMIT = "7b923e60af99239b876f33c192b736623ab573cf"
# GGML_NATIVE is off so that every x86-64 machine with AVX2 runs the same kernels.
CMAKE_FLAGS = ["CMAKE_BUILD_TYPE=Release", "BUILD_SHARED_LIBS=OFF", "GGML_NATIVE=OFF",
               "GGML_CPU_REPACK=ON", "GGML_LLAMAFILE=ON", "GGML_BLAS=OFF", "GGML_OPENMP=ON",
               "LLAMA_OPENSSL=OFF", "LLAMA_BUILD_TESTS=OFF", "LLAMA_BUILD_EXAMPLES=OFF",
               "LLAMA_USE_PREBUILT_UI=OFF", "LLAMA_BUILD_APP=OFF"]
TARGETS = ["llama-server", "llama-perplexity", "llama-quantize"]
MODELS = ["qwen3-0.6b-q8_0-gguf", "qwen3-0.6b-q4_k_m-gguf"]
# WikiText-2 raw, test split (CC BY-SA 3.0, https://arxiv.org/abs/1609.07843).
TEXT = {"repo": "Salesforce/wikitext", "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
        "path": "wikitext-2-raw-v1/test-00000-of-00001.parquet",
        "sha256": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"}
BASE = {"-t": "4", "-tb": "4", "-ub": "16", "-b": "512"}
# ub1 uses one thread: with -ub 1 the threads mostly wait for each other. The thread count can
# change numbers too: a one-token step with 512 or more cache cells splits the attention sum over
# the threads (ggml-cpu/ops.cpp, use_split_kv_path). So read ub1 next to threads1.
VARIANTS = {"repeat": {}, "threads1": {"-t": "1", "-tb": "1"},
            "ub1": {"-ub": "1", "-t": "1", "-tb": "1"}, "no_repack": {"--no-repack": None}}
F32_CONTROL = {"-ctk": "f32", "-ctv": "f32"}
CONTEXT = 512
# At this log level llama.cpp prints the settings it runs with, defaults included. It is set through
# the environment because it changes no number: the recorded command lines stay the plain ones.
TRACE_LOG = {"LLAMA_ARG_LOG_VERBOSITY": "4"}
LOGGED = {"threads": r"n_threads = (\d+)", "threads_batch": r"n_threads_batch = (\d+)",
          "n_ctx": r"\bn_ctx +\= (\d+)", "n_batch": r"\bn_batch +\= (\d+)",
          "n_ubatch": r"\bn_ubatch +\= (\d+)",
          "flash_attn": r"Flash Attention (enabled|not supported)",
          "cache_type_k": r"\bK \((\w+)\):", "cache_type_v": r"\bV \((\w+)\):",
          "cpu_features": r"system_info: .*?\| CPU : (.*?)[ |]*$"}
FULL_STOP = 13  # "." in the Qwen vocabulary
NEAR_TIE = 0.1  # nats between the two best tokens


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hub_file(kind, pin):
    """The path of a pinned file in the Hugging Face cache, after checking its SHA-256."""
    hub = Path(os.environ.get("HF_HUB_CACHE") or
               Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    path = (hub / f"{kind}--{pin['repo'].replace('/', '--')}" / "snapshots" / pin["revision"] /
            pin["path"])
    if not path.exists():
        sys.exit(f"missing {path}; download with: uvx --from huggingface_hub hf download "
                 f"{pin['repo']} {pin['path']} --revision {pin['revision']}"
                 + (" --repo-type dataset" if kind == "datasets" else ""))
    if sha256(path) != pin["sha256"]:
        sys.exit(f"{path}: SHA-256 does not match the pin {pin['sha256']}")
    return path


def run(cmd, log):
    with open(log, "w") as fh:
        if subprocess.run([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT,
                          env=os.environ | TRACE_LOG).returncode:
            sys.exit(f"failed: {' '.join(map(str, cmd))}\nsee {log}")


def build(work, jobs):
    src = work / "llama.cpp"
    if not src.exists():
        run(["git", "clone", "--depth", "1", "--branch", TAG, REPO, src], work / "clone.log")
    head = subprocess.check_output(["git", "-C", src, "rev-parse", "HEAD"], text=True).strip()
    if head != COMMIT:
        sys.exit(f"{src} is at {head}, the pin is {COMMIT}")
    if subprocess.check_output(["git", "-C", src, "status", "--porcelain", "-uno"], text=True):
        sys.exit(f"{src} has local changes")
    out = src / "build"
    run(["cmake", "-S", src, "-B", out, *[f"-D{f}" for f in CMAKE_FLAGS]], work / "configure.log")
    run(["cmake", "--build", out, f"-j{jobs}", "--target", *TARGETS], work / "build.log")
    info = next(out.glob("CMakeFiles/*/CMakeCXXCompiler.cmake")).read_text()
    compiler = " ".join(re.search(rf'CMAKE_CXX_COMPILER_{k} "([^"]*)"', info)[1]
                        for k in ("ID", "VERSION"))
    return out / "bin", compiler


def flat(options):
    return [x for k, v in options.items() for x in ((k,) if v is None else (k, v))]


def shown(cmd):
    """A command line without this machine's folders."""
    return " ".join(Path(c).name if os.sep in str(c) else str(c) for c in cmd)


def settings(log, cmd):
    """The settings that change numbers, as llama.cpp itself logged them. A setting that is not in
    the log stops the run: nothing here is assumed."""
    text = Path(log).read_text()
    found = {k: re.search(v, text, re.M) for k, v in LOGGED.items()}
    if missing := [k for k, v in found.items() if v is None]:
        sys.exit(f"{log} does not state {', '.join(missing)}")
    values = {k: int(v[1]) if v[1].isdigit() else v[1] for k, v in found.items()}
    return {"cmake": CMAKE_FLAGS, "repack": "--no-repack" not in cmd} | values


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def greedy_prompt(url, p):
    prompt, steps = p["input_ids"], len(p["generated_ids"])
    body = {"prompt": prompt, "temperature": 0, "top_k": 1, "n_probs": 5, "return_tokens": True}
    r = post(url + "/completion", body | {"n_predict": steps, "ignore_eos": True,
                                          "cache_prompt": False})
    ids = r["tokens"]
    if r["tokens_evaluated"] != len(prompt) or len(ids) != steps:
        sys.exit(f"{p['id']}: {r['tokens_evaluated']} prompt tokens and {len(ids)} steps, "
                 f"wanted {len(prompt)} (a BOS was added?) and {steps}")
    # The server reports no probabilities for a token that ends inside a UTF-8 character. For such
    # a step, decode its last input token again on the cached prefix and force a whole-character
    # token: the bias changes the choice, not the raw log-probs that are reported.
    # Last step first: each probe cuts the cache at its step, and decoding several tokens again in
    # one batch would change the numbers.
    reported = [c["top_logprobs"] for c in r["completion_probabilities"]]
    rows = [reported.pop(0) if reported and reported[0][0]["id"] == t else None for t in ids]
    for i in reversed(range(steps)):
        if rows[i] is None:
            again = post(url + "/completion", body | {
                "prompt": prompt + ids[:i], "n_predict": 1, "cache_prompt": i > 0,
                "logit_bias": [[FULL_STOP, 1000]]})
            rows[i] = again["completion_probabilities"][0]["top_logprobs"]
    # Every id must be the best token of the raw logits (ignore_eos would show here).
    if reported or ids != [row[0]["id"] for row in rows]:
        sys.exit(f"{p['id']}: a generated id is not the best token of its step")
    used = {k: r["generation_settings"][k] for k in ("temperature", "top_k", "ignore_eos")}
    return used, {
        "id": p["id"], "input_ids": prompt, "generated_ids": ids,
        "second_ids": [row[1]["id"] for row in rows],
        "top2_gaps": [round(row[0]["logprob"] - row[1]["logprob"], 6) for row in rows]}


def greedy(bin_dir, model, options, prompts, log):
    """Greedy ids and top-2 gaps (nats) of every prompt from one llama-server, its command line and
    the settings it reported."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [bin_dir / "llama-server", "-m", model, "-ngl", "0", "-np", "1", "-c", "1024",
           *flat(options), "--host", "127.0.0.1", "--port", str(port)]
    with open(log, "w") as fh:
        server = subprocess.Popen([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT,
                                  env=os.environ | TRACE_LOG)
        try:
            url = f"http://127.0.0.1:{port}"
            for _ in range(600):
                if server.poll() is not None:
                    sys.exit(f"llama-server stopped, see {log}")
                try:
                    urllib.request.urlopen(url + "/health", timeout=5).close()
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                sys.exit(f"llama-server did not become ready, see {log}")
            with urllib.request.urlopen(url + "/props", timeout=60) as reply:
                build_info = json.load(reply)["build_info"]
            if not build_info.endswith(COMMIT[:7]):
                sys.exit(f"the server is build {build_info}, the pin is {COMMIT}")
            used, results = zip(*[greedy_prompt(url, p) for p in prompts], strict=True)
        finally:
            server.terminate()
            server.wait()
    if any(u != used[0] for u in used):
        sys.exit("the prompts ran with different sampling settings")
    return list(results), shown(cmd[:-4]), settings(log, cmd) | used[0] | {"add_bos": False}


def compare_greedy(ref, other):
    """Per prompt: the first step that differs and the reference's top-2 gap there."""
    rows = []
    for a, b in zip(ref, other, strict=True):
        assert a["id"] == b["id"]
        ids = zip(a["generated_ids"], b["generated_ids"], strict=True)
        step = next((i for i, (x, y) in enumerate(ids) if x != y), None)
        row = {"id": a["id"], "first_difference": step}
        if step is not None:
            row |= {"ref_gap": a["top2_gaps"][step], "ref_token": a["generated_ids"][step],
                    "other_token": b["generated_ids"][step],
                    "other_is_ref_second": a["second_ids"][step] == b["generated_ids"][step]}
        rows.append(row)
    return {"equal": sum(r["first_difference"] is None for r in rows), "prompts": len(rows),
            "differences": [r for r in rows if r["first_difference"] is not None]}


class LogProbs:
    """llama-perplexity's --kl-divergence-base file (tools/perplexity/perplexity.cpp)."""

    def __init__(self, path):
        with open(path, "rb") as fh:
            magic, self.n_ctx, self.n_vocab, self.n_chunk = struct.unpack("<8sIii", fh.read(20))
            if magic != b"_logits_":
                sys.exit(f"{path} is not a log-prob file")
            self.tokens = np.fromfile(fh, "<i4", self.n_ctx * self.n_chunk).reshape(
                self.n_chunk, self.n_ctx)
            at = fh.tell()
        self.first = self.n_ctx // 2
        self.rows = self.n_ctx - 1 - self.first  # scored positions per chunk
        self.data = np.memmap(path, "<u2", "r", at,
                              (self.n_chunk, self.rows, 2 * ((self.n_vocab + 1) // 2) + 4))

    def chunk(self, c):
        raw = np.asarray(self.data[c])
        head = raw[:, :4].copy().view("<f4")
        return raw[:, 4:4 + self.n_vocab] * head[:, :1] + head[:, 1:2]


def compare_logprobs(ref_path, other_path):
    a, b = LogProbs(ref_path), LogProbs(other_path)
    shape = (a.n_ctx, a.n_vocab, a.n_chunk)
    if shape != (b.n_ctx, b.n_vocab, b.n_chunk) or not np.array_equal(a.tokens, b.tokens):
        sys.exit("setup mismatch: the two files score different tokens")
    same, gaps, kl, overlap, nll = [], [], [], [], [[], []]
    for c in range(a.n_chunk):
        la, lb = a.chunk(c), b.chunk(c)
        r = np.arange(a.rows)
        order = [np.argpartition(-x, 5, axis=1)[:, :5] for x in (la, lb)]
        order = [np.take_along_axis(o, np.argsort(-x[r[:, None], o], axis=1, kind="stable"), 1)
                 for o, x in zip(order, (la, lb))]
        # Equal best values (the file stores 16 bits) count as agreement.
        same.append(lb[r, order[0][:, 0]] == lb[r, order[1][:, 0]])
        gaps.append(la[r, order[0][:, 0]] - la[r, order[0][:, 1]])
        overlap.append([len(set(x) & set(y)) / 5 for x, y in zip(*order)])
        kl.append(np.where(la > -16, np.exp(la) * (la - lb), 0).sum(1, dtype=np.float64))
        target = a.tokens[c, a.first + 1:]
        for out, x in zip(nll, (la, lb)):
            out.append(-x[r, target])
    same, gaps, kl = np.concatenate(same), np.concatenate(gaps), np.concatenate(kl)
    clear = gaps >= NEAR_TIE
    wrong = np.sort(gaps[~same])[::-1]
    first = int(np.argmin(same)) if len(wrong) else None
    return {"positions": len(same), "top1_agree": round(float(same.mean()), 5),
            "top1_differ": len(wrong), "near_ties": int((~clear).sum()),
            "clear_positions": int(clear.sum()),
            "clear_differ": int((~same & clear).sum()),
            "clear_top1_agree": round(float(same[clear].mean()), 5),
            "largest_gaps_where_different": [round(float(g), 4) for g in wrong[:5]],
            "first_difference": None if first is None else
            {"chunk": first // a.rows, "position": a.first + first % a.rows},
            "top5_overlap": round(float(np.concatenate(overlap).mean()), 5),
            "kl_mean": float(f"{kl.mean():.4g}"), "kl_max": float(f"{kl.max():.4g}"),
            "ppl_ref": round(float(np.exp(np.concatenate(nll[0]).mean())), 4),
            "ppl_other": round(float(np.exp(np.concatenate(nll[1]).mean())), 4)}


def teacher_forced(bin_dir, model, options, text, chunks, out, log):
    cmd = [bin_dir / "llama-perplexity", "-m", model, "-ngl", "0", "-f", text, "-c", str(CONTEXT),
           "--chunks", str(chunks), *flat(options), "--kl-divergence-base", out]
    run(cmd, log)
    return shown(cmd), settings(log, cmd)


def make(args):
    import pyarrow.parquet as pq

    out, work = args.out.resolve(), args.work.resolve()
    if out.is_relative_to(ROOT / "tests" / "golden") or "tests/golden" in out.as_posix():
        sys.exit("refusing to write into tests/golden/: Santhosh locks goldens (D27)")
    for d in (out, work / "ref", work / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    bin_dir, compiler = build(work, args.jobs)
    text = work / "wikitext-2-raw-test.txt"
    table = pq.read_table(hub_file("datasets", TEXT))
    text.write_text("".join(table["text"].to_pylist()), encoding="utf-8")
    prompts = json.loads((ROOT / "tests/golden/qwen3-0.6b/manifest.json").read_text())["prompts"]
    report = {"llama_cpp": {"tag": TAG, "commit": COMMIT, "cmake": CMAKE_FLAGS,
                            "compiler": compiler},
              "text": TEXT | {"text_sha256": sha256(text)}, "context": CONTEXT,
              "chunks": args.chunks, "near_tie_nats": NEAR_TIE, "models": {}}
    for name in args.models.split(","):
        m = json.loads((ROOT / "src/models/manifests" / f"{name}.json").read_text())
        pin = {"repo": m["repo"], "revision": m["revision"]} | m["files"][0]
        gguf = hub_file("models", pin)
        ref_dir = work / "ref" / name
        ref_dir.mkdir(exist_ok=True)
        (out / name).mkdir(exist_ok=True)

        def measure(label, model, options):
            t = time.monotonic()
            log = work / "logs" / f"{name}.{label}"
            ids, cmd, used = greedy(bin_dir, model, options, prompts, f"{log}.server.log")
            info = {"greedy_command": cmd, "greedy_settings": used}
            kld = None
            if not args.greedy_only:
                kld = ref_dir / f"{label}.kld"
                cmd, used = teacher_forced(bin_dir, model, options, text, args.chunks, kld,
                                           f"{log}.perplexity.log")
                info |= {"teacher_forced_command": cmd, "teacher_forced_settings": used}
            print(f"{name} {label}: {time.monotonic() - t:.0f} s", flush=True)
            return ids, kld, info

        source = {"repo": pin["repo"], "revision": pin["revision"], "file": pin["path"],
                  "sha256": pin["sha256"]}

        def write_candidate(file_name, ids, info, extra):
            path = out / name / file_name
            path.write_text(json.dumps({"llama_cpp": f"{TAG} ({COMMIT})"} | source | extra | {
                "command": info["greedy_command"],
                "settings": {"compiler": compiler} | info["greedy_settings"],
                "prompts": ids}, indent=1) + "\n")
            return sha256(path)

        base_ids, base_kld, entry = measure("base", gguf, BASE)
        entry |= source | {
            "greedy_sha256": write_candidate("llama_cpp_greedy.json", base_ids, entry, {})}
        if base_kld:
            entry["teacher_forced_sha256"] = sha256(base_kld)
        entry["compared_with_base"] = {}
        runs = {} if args.greedy_only else {k: (gguf, BASE | v) for k, v in VARIANTS.items()}
        if args.f32_control:
            f32 = work / "ref" / f"{name}.f32.gguf"
            cmd = [bin_dir / "llama-quantize", "--allow-requantize", gguf, f32, "F32", "4"]
            run(cmd, work / "logs" / f"{name}.quantize.log")
            made = {"f32_file": {"file": f32.name, "sha256": sha256(f32), "command": shown(cmd)}}
            runs["f32_control"] = (f32, BASE | F32_CONTROL)
        for label, (model, options) in runs.items():
            ids, kld, info = measure(label, model, options)
            (ref_dir / f"{label}.greedy.json").write_text(json.dumps({"prompts": ids}) + "\n")
            result = {"commands": info, "greedy": compare_greedy(base_ids, ids)}
            if kld:
                result["teacher_forced"] = compare_logprobs(base_kld, kld)
            if label == "f32_control":
                result |= made | {
                    "greedy_sha256": write_candidate("llama_cpp_f32_greedy.json", ids, info, made)}
                f32.unlink()  # 2.4 GB, remade by the command above
            elif kld:
                kld.unlink()  # 78 MB per chunk
            entry["compared_with_base"][label] = result
        report["models"][name] = entry
        (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"candidates and report.json are in {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("make")
    p.add_argument("--work", type=Path, required=True, help="llama.cpp, logs and large files")
    p.add_argument("--out", type=Path, required=True, help="the candidate files")
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--chunks", type=int, default=8,
                   help="chunks of 512 tokens; the last 255 positions of each are scored")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--f32-control", action="store_true")
    p.add_argument("--greedy-only", action="store_true",
                   help="only the greedy files: no teacher-forced run, no self-floor")
    p = sub.add_parser("compare")
    p.add_argument("ref", type=Path)
    p.add_argument("other", type=Path)
    args = ap.parse_args()
    if args.mode == "make":
        make(args)
    else:
        print(json.dumps(compare_logprobs(args.ref, args.other), indent=1))


if __name__ == "__main__":
    main()
