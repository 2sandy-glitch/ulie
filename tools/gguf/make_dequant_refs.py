#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes the GGUF dequantisation reference files (T42, T43) into tests/golden/gguf-dequant/.

For each ggml type, one safetensors file holds cases: `<case>.blocks` (the raw block bytes, I8)
and `<case>.values` (what llama.cpp's own reference dequantiser, the pinned `gguf` package from
the llama.cpp repository, makes of them, F32). Cases come from two places:

- real tensors of the pinned Qwen3-0.6B GGUF files (src/models/manifests/*gguf*.json): the first
  and the last 64 blocks of chosen tensors;
- synthetic blocks from a fixed seed: random bytes, plus edge scales and values (zero, negative
  zero, subnormal, largest finite, infinity, NaN).

Santhosh reviews and locks these files (D27); this script never overwrites them unless --force.
Usage: tools/gguf/.venv/bin/python tools/gguf/make_dequant_refs.py [--types F32,F16,BF16,Q8_0]
"""

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import gguf
import numpy as np
from gguf.quants import dequantize

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "golden" / "gguf-dequant"
Q = gguf.GGMLQuantizationType
EDGE_HALVES = [0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF, 0x7C00,
               0xFC00, 0x7E00, 0x7C01, 0xFE00]
EDGE_BF16 = [0x0000, 0x8000, 0x0001, 0x007F, 0x0080, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x7F80,
             0xFF80, 0x7FC0, 0x7F81, 0xFFC0]

# Real tensors sampled per type: (manifest, tensor name).
REAL = {
    "F32": [("qwen3-0.6b-q8_0-gguf.json", "output_norm.weight"),
            ("qwen3-0.6b-q8_0-gguf.json", "blk.0.attn_q_norm.weight")],
    "Q8_0": [("qwen3-0.6b-q8_0-gguf.json", "token_embd.weight"),
             ("qwen3-0.6b-q8_0-gguf.json", "blk.0.attn_q.weight"),
             ("qwen3-0.6b-q8_0-gguf.json", "blk.27.ffn_down.weight")],
    "Q4_K": [("qwen3-0.6b-q4_k_m-gguf.json", "blk.0.attn_q.weight"),
             ("qwen3-0.6b-q4_k_m-gguf.json", "blk.27.ffn_up.weight")],
    "Q6_K": [("qwen3-0.6b-q4_k_m-gguf.json", "token_embd.weight"),
             ("qwen3-0.6b-q4_k_m-gguf.json", "blk.0.ffn_down.weight")],
}
SAMPLE_BLOCKS = 64


def hub_file(manifest_name):
    m = json.loads((ROOT / "src" / "models" / "manifests" / manifest_name).read_text())
    hub = Path(os.environ.get("HF_HUB_CACHE") or
               Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    folder = "models--" + m["repo"].replace("/", "--")
    f = m["files"][0]
    path = hub / folder / "snapshots" / m["revision"] / f["path"]
    if not path.exists():
        sys.exit(f"missing {path}; download with: uvx --from huggingface_hub hf download "
                 f"{m['repo']} {f['path']} --revision {m['revision']}")
    return path, f["sha256"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def real_cases(type_name, readers):
    cases = {}
    for manifest, name in REAL.get(type_name, []):
        reader = readers[manifest]
        t = next(t for t in reader.tensors if t.name == name)
        assert t.tensor_type.name == type_name, (name, t.tensor_type.name)
        blck, size = gguf.GGML_QUANT_SIZES[t.tensor_type]
        raw = np.frombuffer(reader.data, dtype=np.uint8, count=int(t.n_bytes),
                            offset=int(t.data_offset))
        n_blocks = raw.size // size
        take = min(SAMPLE_BLOCKS, n_blocks)
        for where, first in (("first", 0), ("last", n_blocks - take)):
            cases[f"{name}.{where}"] = raw[first * size:(first + take) * size].copy()
    return cases


def synthetic_cases(type_name, rng):
    qtype = Q[type_name]
    blck, size = gguf.GGML_QUANT_SIZES[qtype]
    cases = {"random": rng.integers(0, 256, size=16 * size, dtype=np.uint8)}
    if type_name == "F16":
        cases["edges"] = np.array(EDGE_HALVES, dtype="<u2").view(np.uint8)
    elif type_name == "BF16":
        cases["edges"] = np.array(EDGE_BF16, dtype="<u2").view(np.uint8)
    elif type_name == "F32":
        cases["edges"] = np.array([0.0, -0.0, 1e-45, 3.4e38, np.inf, -np.inf, np.nan],
                                  dtype="<f4").view(np.uint8)
    else:
        # One block per edge value of each f16 scale field, the rest of the block random:
        # d (and dmin for Q4_K / Q5_K) lead the block; Q6_K keeps d in its last two bytes.
        fields = {"Q6_K": {"d": size - 2}, "Q4_K": {"d": 0, "dmin": 2},
                  "Q5_K": {"d": 0, "dmin": 2}}.get(type_name, {"d": 0})
        for field, at in fields.items():
            blocks = rng.integers(0, 256, size=(len(EDGE_HALVES), size), dtype=np.uint8)
            for i, h in enumerate(EDGE_HALVES):
                blocks[i, at:at + 2] = np.frombuffer(struct.pack("<H", h), dtype=np.uint8)
            cases["edge_scales" if field == "d" else f"edge_{field}"] = blocks.reshape(-1)
    return cases


def write_safetensors(path, tensors):
    header, offset, blobs = {}, 0, []
    for name in sorted(tensors):
        arr = tensors[name]
        data = arr.tobytes()
        dtype = "I8" if arr.dtype == np.uint8 else "F32"
        header[name] = {"dtype": dtype, "shape": [arr.size],
                        "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    text = json.dumps(header, separators=(",", ":"))
    text += " " * ((8 - len(text) % 8) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(text)) + text.encode() + b"".join(blobs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", default="F32,F16,BF16,Q8_0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    readers, sources = {}, {}
    for manifest in sorted({m for v in REAL.values() for m, _ in v}):
        path, want = hub_file(manifest)
        got = sha256(path)
        if got != want:
            sys.exit(f"{path}: sha256 {got} does not match the manifest {want}")
        readers[manifest] = gguf.GGUFReader(path)
        sources[manifest] = want
    rng = np.random.default_rng(20261210)
    index = {"gguf_package": gguf.__version__ if hasattr(gguf, "__version__") else
             __import__("importlib.metadata").metadata.version("gguf"),
             "numpy": np.__version__, "sources": sources, "types": {}}
    for type_name in args.types.split(","):
        out = OUT / f"{type_name}.safetensors"
        if out.exists() and not args.force:
            sys.exit(f"{out} exists (locked by Santhosh); pass --force only with his OK")
        qtype = Q[type_name]
        cases = real_cases(type_name, readers) | synthetic_cases(type_name, rng)
        tensors = {}
        for name, raw in cases.items():
            values = dequantize(raw, qtype).astype(np.float32).reshape(-1)
            tensors[f"{name}.blocks"] = raw
            tensors[f"{name}.values"] = values
        write_safetensors(out, tensors)
        index["types"][type_name] = {"file": out.name, "cases": sorted(cases),
                                     "sha256": sha256(out)}
        print(f"{out}: {len(cases)} cases")
    idx = OUT / "index.json"
    old = json.loads(idx.read_text()) if idx.exists() else {"types": {}}
    old_types = old.get("types", {})
    old_types.update(index["types"])
    index["types"] = old_types
    idx.write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
