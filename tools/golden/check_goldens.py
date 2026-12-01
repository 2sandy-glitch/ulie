#!/usr/bin/env python3
"""Re-verify the golden files against their manifests (task T06, D27).

Owner: Santhosh. Development only. Standard library only, so CI and reviewers can run it with any
Python 3.9+ without the tools venv.

For every tests/golden/<model>/manifest.json it checks that:
  - every file listed in "files" exists and its sha256 matches;
  - every prompt's file is listed with the same sha256;
  - the safetensors header lists exactly the tensor names and shapes the manifest records;
  - input_ids and generated_ids in the file equal the ids in the manifest;
  - no unlisted .safetensors file sits in the model folder.

Usage:
  python3 tools/golden/check_goldens.py [ROOT]      ROOT defaults to tests/golden
Exit codes: 0 all good, 1 a mismatch, 2 usage error or nothing to check.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parent.parent.parent / "tests" / "golden"
INT_DTYPES = {"I32": "<i", "I64": "<q"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_safetensors(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    (n,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + n])
    return header, data[8 + n :]


def int_tensor(header: dict, body: bytes, name: str) -> list[int]:
    info = header[name]
    fmt = INT_DTYPES[info["dtype"]]
    start, end = info["data_offsets"]
    return [v[0] for v in struct.iter_unpack(fmt, body[start:end])] if end > start else []


def check_model(mdir: Path) -> list[str]:
    errors: list[str] = []
    manifest = json.loads((mdir / "manifest.json").read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    for fname, digest in files.items():
        path = mdir / fname
        if not path.is_file():
            errors.append(f"{mdir.name}/{fname}: missing")
        elif sha256_file(path) != digest:
            errors.append(f"{mdir.name}/{fname}: sha256 mismatch")
    for extra in sorted(p.name for p in mdir.glob("*.safetensors")):
        if extra not in files:
            errors.append(f"{mdir.name}/{extra}: not listed in manifest")
    for prompt in manifest.get("prompts", []):
        fname = prompt["file"]
        where = f"{mdir.name}/{fname}"
        if files.get(fname) != prompt["sha256"]:
            errors.append(f"{where}: prompt sha256 differs from files table")
        path = mdir / fname
        if not path.is_file():
            continue
        header, body = read_safetensors(path)
        header.pop("__metadata__", None)
        shapes = {k: v["shape"] for k, v in header.items()}
        if shapes != prompt["tensors"]:
            errors.append(f"{where}: tensor names or shapes differ from manifest")
            continue
        if int_tensor(header, body, "input_ids") != prompt["input_ids"]:
            errors.append(f"{where}: input_ids differ from manifest")
        if int_tensor(header, body, "generated_ids") != prompt["generated_ids"]:
            errors.append(f"{where}: generated_ids differ from manifest")
    return errors


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    manifests = sorted(root.glob("*/manifest.json"))
    if not manifests:
        print(f"check_goldens: no */manifest.json under {root}", file=sys.stderr)
        return 2
    errors: list[str] = []
    nfiles = 0
    for m in manifests:
        errs = check_model(m.parent)
        n = len(json.loads(m.read_text(encoding="utf-8")).get("files", {}))
        nfiles += n
        status = "OK" if not errs else f"FAILED ({len(errs)})"
        print(f"{m.parent.name:<16} {n:>3} files  {status}")
        errors += errs
    for e in errors:
        print(f"  {e}", file=sys.stderr)
    if errors:
        print(f"check_goldens: FAILED, {len(errors)} problem(s)", file=sys.stderr)
        return 1
    print(f"check_goldens: OK, {len(manifests)} models, {nfiles} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
