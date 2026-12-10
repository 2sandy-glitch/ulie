# GGUF reference tools (T42, T43)

`make_dequant_refs.py` writes the dequantisation references that the CPU GGUF kernels must equal
bit for bit: `tests/golden/gguf-dequant/<type>.safetensors` and `index.json`. Each case is raw
block bytes (`<case>.blocks`, I8) and the float32 values (`<case>.values`) that the reference
dequantiser of the llama.cpp repository (the `gguf` Python package, MIT) gives for them. ADR-0010
names ggml as the test oracle.

Cases: the first and last 64 blocks of chosen tensors of the pinned Qwen3-0.6B GGUF files
(`src/models/manifests/*gguf*.json`, SHA-256 checked first), and synthetic blocks from a fixed
seed (random bytes and edge scales: zeros, subnormals, largest finite, infinities, NaNs).

Like every golden, the files are proposed by a script and locked by Santhosh (D27). The script
refuses to overwrite them without `--force`. Python is used only here, never at run time.

```sh
make gguf-refs-venv                    # tools/gguf/.venv, pinned (uv)
make gguf-refs                         # F32, F16, BF16, Q8_0 (T42)
make gguf-refs GGUF_TYPES=Q4_K,Q5_K,Q6_K   # K-quants (T43); Q5_K synthetic only
```

The same run twice gives byte-identical files. To update the pins:

```sh
uv pip compile tools/gguf/requirements.in --python-version 3.12 -o tools/gguf/requirements.txt
```
