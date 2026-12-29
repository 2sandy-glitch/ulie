#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# dequant_reference.py: FP32 weights of a GPTQ or AWQ INT4 checkpoint, by the unpacking rule of the
# tools that write them, as SHA-256 per tensor. An independent check of src/models/int4_weights.cpp:
# it shares no code with ULIE and needs only numpy.
"""Usage: python3 -I dequant_reference.py MODEL_DIR [--layers 0,11,23] > reference.json"""

import argparse
import hashlib
import json
import mmap
import sys
from pathlib import Path

import numpy as np

DTYPES = {"F32": "<f4", "F16": "<f2", "I32": "<i4"}
PROJECTIONS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]


class Safetensors:
    """Reads tensors of one safetensors file by name."""

    def __init__(self, path):
        with open(path, "rb") as f:
            self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        length = int.from_bytes(self.data[:8], "little")
        self.header = json.loads(self.data[8 : 8 + length])
        self.start = 8 + length

    def get(self, name):
        entry = self.header[name]
        begin, end = entry["data_offsets"]
        raw = self.data[self.start + begin : self.start + end]
        if entry["dtype"] == "BF16":  # numpy has no BF16: it is the top half of an FP32
            wide = np.frombuffer(raw, "<u2").astype("<u4") << 16
            return wide.view("<f4").reshape(entry["shape"])
        return np.frombuffer(raw, DTYPES[entry["dtype"]]).reshape(entry["shape"])


def fields(words):
    """The eight 4-bit fields of every int32, low bits first, on a new last axis."""
    return (words[..., None] >> np.arange(0, 32, 4, dtype=np.int32)) & 15


def gptq_weight(st, module, zero_offset):
    """AutoGPTQ and GPTQModel, QuantLinear without a kernel: [in, out] codes, then transposed."""
    qweight, qzeros = st.get(module + ".qweight"), st.get(module + ".qzeros")
    scales, g_idx = st.get(module + ".scales"), st.get(module + ".g_idx")
    codes = fields(qweight).transpose(0, 2, 1).reshape(-1, qweight.shape[1])
    zeros = fields(qzeros).reshape(scales.shape) + zero_offset
    if zeros.max() > 15:
        sys.exit(f"{module}: a stored zero point of 15 has no agreed meaning")
    return ((codes - zeros[g_idx]).astype(np.float32) * scales[g_idx].astype(np.float32)).T


def awq_weight(st, module, group_size):
    """AutoAWQ, unpack_awq and dequantize_gemm: [in, out], outputs interleaved inside a word."""
    order = [0, 4, 1, 5, 2, 6, 3, 7]
    qweight, qzeros = st.get(module + ".qweight"), st.get(module + ".qzeros")
    scales = st.get(module + ".scales")
    codes = fields(qweight)[:, :, order].reshape(qweight.shape[0], -1)
    zeros = fields(qzeros)[:, :, order].reshape(qzeros.shape[0], -1)
    group = group_size if group_size > 0 else qweight.shape[0]
    steps = codes - np.repeat(zeros, group, axis=0)
    wide = np.repeat(scales, group, axis=0)
    weight = steps.astype(np.float32) * wide.astype(np.float32)
    if scales.dtype == np.float16:
        # AutoAWQ multiplies in FP16. That product is the exact FP32 one, rounded once.
        half = steps.astype(np.float16) * wide
        if not np.array_equal(half, weight.astype(np.float16)):
            sys.exit(f"{module}: the FP16 product is not the rounded FP32 product")
    return weight.T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--layers", help="comma-separated; default: first, middle and last")
    args = parser.parse_args()

    config = json.loads((args.model_dir / "config.json").read_text())
    quant, count = config["quantization_config"], config["num_hidden_layers"]
    if quant["bits"] != 4:
        sys.exit("not a 4-bit checkpoint")
    method = quant["quant_method"]
    layers = (
        [int(x) for x in args.layers.split(",")] if args.layers else [0, count // 2, count - 1]
    )
    st = Safetensors(args.model_dir / "model.safetensors")
    tensors = {}
    for layer in layers:
        for projection in PROJECTIONS:
            module = f"model.layers.{layer}.{projection}"
            if method == "gptq":
                v2 = quant.get("checkpoint_format") == "gptq_v2"
                weight = gptq_weight(st, module, 0 if v2 else 1)
            elif method == "awq" and quant["version"].lower() == "gemm":
                weight = awq_weight(st, module, quant["group_size"])
            else:
                sys.exit(f"cannot unpack {method}")
            weight = np.ascontiguousarray(weight).astype("<f4")
            tensors[module] = {
                "shape": list(weight.shape),
                "sha256": hashlib.sha256(weight.tobytes()).hexdigest(),
                "first": [float(x) for x in weight[0, :4]],
            }
    # Folder name of the Hugging Face cache: the revision.
    json.dump({"revision": args.model_dir.name, "tensors": tensors}, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
