# GGUF reference tools (T42, T43, T44)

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

## llama.cpp reference for T44 (issue #42)

`make_llama_cpp_ref.py` builds llama.cpp at a pinned commit (CPU only) and records what it answers on
the pinned Qwen3-0.6B GGUF files, so that ULIE can be compared with it. One command:

```sh
W=<big folder outside the repo>
uv venv --python 3.12 "$W/venv"
VIRTUAL_ENV="$W/venv" uv pip install -r tools/gguf/requirements-llama-ref.txt
"$W/venv/bin/python" tools/gguf/make_llama_cpp_ref.py make --work "$W" --out "$W/candidate" \
    --f32-control
```

It needs git, CMake, a C++ compiler, an x86-64 CPU with AVX2, about 10 GB in `--work`, and the two
GGUF files and the text in the Hugging Face cache (SHA-256 checked; the message for a missing file
says how to download it).

| Output | What it is |
|---|---|
| `<out>/<manifest>/llama_cpp_greedy.json` | Greedy ids of the 8 golden prompts, in the format `ulie_gguf_forward_tests` reads, plus the second-best token and the gap in nats between the two at each step. Says where it comes from: `repo`, `revision`, `file` and `sha256` of the GGUF file, the llama.cpp commit, `command`, `settings` and the `input_ids` of every prompt |
| `<out>/<manifest>/llama_cpp_f32_greedy.json` | With `--f32-control`: the same for llama.cpp on the file's weights as F32. `f32_file` says how that file was made (`llama-quantize --allow-requantize`) and its SHA-256; `sha256` is still the pinned GGUF file |
| `<out>/report.json` | Pins, flags, compiler, command lines, SHA-256, and every comparison below |
| `<work>/ref/<manifest>/base.kld` | Teacher-forced log-probs, llama.cpp's `--kl-divergence-base` format. Large, stays outside git |

**Input.** Greedy: token ids, no BOS, EOS ignored, as many steps as the Hugging Face golden.
Teacher-forced: the first 8 chunks of 512 tokens of WikiText-2 raw, test split
([Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext), CC BY-SA 3.0); the last
255 positions of each chunk are scored, 2040 in total.

**Self-floor.** The same runs are repeated with a run setting changed and compared with the base
(`-t 4 -ub 16 -b 512`): nothing changed, one thread, `-ub 1` (on one thread), `--no-repack`.
llama.cpp quantises activations to 8 bits for quantised weights, and its kernels differ by batch
size, so it does not always agree with itself. An engine cannot be asked to agree better than that.
The thread count is part of the settings: a one-token step after more than 256 tokens splits the
attention sum over the threads, which changes the rounding. Read `-ub 1` next to one thread.

**`--f32-control`.** Also runs llama.cpp on the same weights dequantised to F32, with an F32 KV
cache. That is the arithmetic ULIE uses today, so this run separates "ULIE computes something else"
from "8-bit activations round differently".

`--greedy-only` remakes just the greedy files, in a few minutes: no teacher-forced run, no self-floor.

`compare REF OTHER` prints the same teacher-forced numbers for any second file in that format.
Its `ppl_*` values are for comparing two files only: the format cuts log-probs off at 16 below the
best one, so they are slightly lower than the perplexity `llama-perplexity` prints.

`settings` is read from llama.cpp's own log and replies, so it also shows the defaults that change
numbers (flash attention, KV type, CPU features). A setting that llama.cpp does not state stops the
run.

The script refuses to write below `tests/golden/`. Santhosh checks a candidate and locks it (D27).
The pins are updated as above, with `requirements-llama-ref.in` and `.txt`.
