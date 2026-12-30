# tools/quality/

**Owner:** Santhosh · **Status:** in progress (T50) · **Last updated:** 2026-12-30

`ulie-quality` measures how much worse a quantised model is than its original. Both models read the
same text, and at every scored position the tool compares their full next-token distributions. It is
a development tool built from ULIE's own model code; the `ulie` program does not contain it.

There is no pass bar yet. Santhosh sets it (D27, [#58](https://github.com/2sandy-glitch/ulie/issues/58)).

## Run it

```bash
# 1. the text (4.7 MB download, checked by SHA-256 again when it is read)
curl -LO https://huggingface.co/datasets/ggml-org/ci/resolve/927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip
echo "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11  wikitext-2-raw-v1.zip" | sha256sum -c
python3 -m zipfile -e wikitext-2-raw-v1.zip .

# 2. the original model, once
M=~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/<revision>
build/cuda/tools/quality/ulie-quality reference --model $M --weights bf16 --device cuda:0 \
    --text wikitext-2-raw/wiki.test.raw --label <machine label> --output qwen3-0.6b-bf16.ref

# 3. every quantised version, now or later, on this machine or another
build/cuda/tools/quality/ulie-quality compare --model $M --weights int8 --device cuda:0 \
    --reference qwen3-0.6b-bf16.ref --label <machine label> --output int8.json
build/cpu/tools/quality/ulie-quality compare --model Qwen3-0.6B-Q4_K_M.gguf --weights gguf \
    --reference qwen3-0.6b-bf16.ref --label <machine label> --output q4_k_m.json
```

The two models are never loaded together, so each may fill the card. `--positions scores.csv` also
writes every position's score. Exit code: 0 done, 1 error, 2 wrong options.

| `--weights` | `--model` | Devices |
|---|---|---|
| `f32`, `bf16`, `f16`, `int8` | The folder of the original; ULIE rounds its weights | CPU, GPU |
| `int4` | The folder of a GPTQ or AWQ checkpoint (T46, T47) | CPU, GPU |
| `gguf` | A GGUF file of a model that ULIE can load (T44) | CPU |

A weight type that the model does not have is refused, so a report cannot name a wrong one. A GGUF file
is never the reference, because it has no `tokenizer.json`. An INT4 checkpoint may be: its CPU pass shows
what the GPU kernels change.

### On a 6 GB NVIDIA card

Build in the CUDA container (`ulie-cuda-tools`), then run the two commands of steps 2 and 3 on the
machine with the card:

```bash
docker run --rm -v "$PWD":/src -w /src ulie-cuda-tools bash -c \
    'cmake --preset cuda -DULIE_WERROR=ON -DCMAKE_CUDA_ARCHITECTURES=86-real && cmake --build build/cuda -j4'
```

Qwen3-0.6B needed 1.4 GB of card memory with BF16 weights and 1.0 GB with INT8. A shorter run:
`--chunks 32`. `--force-impl gemm:generic` uses ULIE's own GEMM, which keeps the activations in FP32.

## What it reports

| Line | Meaning |
|---|---|
| KL divergence: mean, median, p99, max | KL(original ‖ quantised) in nats: 0 when both give every token the same probability |
| same best token | Share of positions where greedy decoding would pick the same token |
| different best token, near-ties | How often it would not, and how often the original's two best logits were closer than 0.001 there (`near_tie_gap_abs` of the golden checks; here it is only a label) |
| reference gap there | The original's lead at those positions. Small gaps: it was undecided anyway |
| perplexity | exp of the mean surprise at the real next token, for both models |
| change in nats per token | The difference of the two log-perplexities, with its error |

The JSON also names both models (repository, revision, hash of `config.json` or of the GGUF file), their
weight types (for a GGUF file, how many tensors have which type), devices, GEMM kernels and ULIE
commits, the text and its hash, the cutting, and the mean of every chunk. It holds no local path and
no host name.

The standard error comes from the spread of the chunk means. Positions of one chunk share their
text, so treating them as independent would make the error look about a third too small.

## How it works

- The tokenised text is cut into chunks of 512 tokens, spread evenly over the whole file, never
  overlapping. Every chunk is a sequence of its own. Its first half is context only, so no score
  comes from a nearly empty context. A model with a BOS token gets it at the start of each chunk.
- The reference pass saves one distribution per scored position. The comparison reads the token ids
  from that file, so both models see the same ids even if their tokenizer files differ.
- The file is a safetensors file with a digest over all its data. A damaged, shortened or foreign
  file, another format number, and a model of another architecture or size are refused.
- The same row always gives the same bits, so a model compared with itself scores exactly 0.

### The CPU and the weight types

The CPU model computes in FP32 only. For `bf16`, `f16` and `int8` it runs with the FP32 values those
types hold after rounding, by the same rules as the GPU model. INT4 projections and GGUF tensors are
widened to FP32 as they are; the embedding and the LM head of a GPTQ or AWQ checkpoint are rounded to
BF16, as on a GPU. A 16-bit vendor GEMM on a GPU also rounds the activations; the CPU does not imitate
that.

## Size and error of the reference file

A full distribution takes 608 KB per position for Qwen3 (151,936 FP32 values). The file keeps the
most likely tokens of each position until at most `--rest-mass` of the probability is left, and the
rest as one lump. Best token, its lead and the next token's probability are stored exactly, so
only the KL divergence is affected, and only downwards: the lump hides the divergence inside it
(log-sum inequality). `--rest-mass 0` keeps every token, to measure that error for a new model.

Measured on the CPU with Qwen3-0.6B against exact files (`--rest-mass 0`), for two candidates: INT8
weights (2,048 positions, exact mean KL 0.00096) and crude round-to-nearest 4-bit weights in groups
of 32 (1,024 positions, exact mean KL 0.218; not a real INT4 method, only a much worse model):

| `--rest-mass` | KB per position | INT8: error of mean KL | 4-bit: error of mean KL | 4-bit: error of p99 |
|---|---|---|---|---|
| 0 | 1,215 | 0 | 0 | 0 |
| 1e-4 | 231-285 | -0.02% | -0.02% | -0.01% |
| 1e-3 | 72-93 | -0.19% | -0.15% | -0.06% |
| 3e-3 | 35-46 | -0.54% | -0.44% | -0.18% |
| **1e-2 (default)** | **12-18** | **-1.7%** | **-1.4%** | **-0.7%** |
| 3e-2 | 4.5-6.1 | -4.9% | -4.2% | -2.1% |
| 1e-1 | 1.0-1.4 | -14% | -13% | -6.6% |

A default run (128 chunks, 32,768 positions) therefore writes about 440 MB. Keeping a fixed number
of tokens was worse at the same size: the best 1,024 tokens take 8.2 KB and lose 2.6%.

## How much text is enough

INT8 against BF16 weights, Qwen3-0.6B on the CPU, 32 chunks (8,192 scored positions) divided into
separate groups. Each cell is the lowest and highest result of the groups:

| Chunks | Tokens read | Positions | Mean KL | p99 KL | Max KL | Same best token | Reference perplexity |
|---|---|---|---|---|---|---|---|
| 2 | 1,024 | 512 | 0.00076-0.00115 | 0.0038-0.0086 | 0.007-0.075 | 97.5-98.8% | 12.3-31.1 |
| 4 | 2,048 | 1,024 | 0.00084-0.00106 | 0.0050-0.0069 | 0.014-0.075 | 98.1-98.5% | 15.5-27.7 |
| 8 | 4,096 | 2,048 | 0.00086-0.00097 | 0.0052-0.0069 | 0.019-0.075 | 98.2-98.5% | 15.6-22.4 |
| 16 | 8,192 | 4,096 | 0.00087-0.00095 | 0.0059-0.0062 | 0.067-0.075 | 98.3-98.4% | 18.1-20.4 |
| 32 | 16,384 | 8,192 | 0.00091 | 0.0060 | 0.075 | 98.35% | 19.2 |

- The standard error of the mean KL is 5.1% with 8 chunks (a separate run) and 3.2% with 32. It
  shrinks with the square root of the length, so the default of 128 chunks (65,536 tokens) should
  give about 1.6%, the size of the reference file's own error. More text would not help much.
- For a quick look, 16 chunks are enough: the two halves differ by 9%.
- **The maximum is not a stable number.** It grows with the length of the run. Compare it only
  between runs with the same chunks.
- **Perplexity depends mostly on which text was cut out.** Compare it only between two models on
  the same positions; the tool's "change in nats per token" does that.

## Batch size, threads and device

Measured with Qwen3-0.6B, INT8 against BF16:

| Change | Effect |
|---|---|
| CPU: `--batch` 32, 128 or 512; 1 or 4 BLAS threads | None: every position's score is the same |
| CPU: ULIE's `blocked` GEMM for OpenBLAS (`--force-impl gemm:blocked`) | Per position at most 1.1e-6 nats, mean 3e-10: the order of the additions |
| CPU: `f32` for `bf16` weights | None: the checkpoint is stored in BF16, so both hold the same values |
| GPU (`pc-2`) for CPU, 8 chunks | Mean KL 0.00102 for 0.00094, 8% higher; same best token 98.29% on both |

The last row has a likely cause: a GPU's 16-bit GEMM also rounds the activations, and the CPU's does
not. With INT8 weights only the LM head, which stays in 16 bits, goes through it. With BF16 weights
every layer does. The GPU batch size may matter in the same way, because short INT8 batches (32
tokens or fewer) use another kernel. Keep one `--batch` and one `--force-impl` for runs that are
compared; the JSON records both. Neither effect has been measured separately on the real model yet;
running both passes with `--force-impl gemm:generic` would show the first.

A second implementation agrees: Hugging Face Transformers in FP32, with the INT8 rounding written
again in Python, gives a mean KL of 0.0009663 where the tool gives 0.0009648 (512 positions,
`--rest-mass 1e-3`), at most 2.2e-5 apart per position, and the same verdict on the best token
at every position.

## The text

WikiText-2 raw, test split: `wiki.test.raw`, 1,290,590 bytes,
SHA-256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`.

- **Why:** plain English prose that quantisation papers and llama.cpp's `llama-perplexity` use too,
  so the numbers can be set beside theirs; small; free to use. TB-18 asks for it.
- **Licence:** CC BY-SA, from Wikipedia ([dataset card](https://huggingface.co/datasets/Salesforce/wikitext);
  its metadata says 3.0, its text 4.0). The text is downloaded, not committed.
- The pinned file is byte for byte the test split of `Salesforce/wikitext` at revision
  `b08601e04326c79dfdd32d625aee71d232d685c3`.
- It is English encyclopedia text only: it says nothing about code, maths, other languages or chat.

Another text needs its own `--text-sha256`; the report then names that file and hash.

## Not here yet

- **GGUF files on a GPU:** ULIE runs them on the CPU only. Another weight format needs one branch in
  `DeviceModel::load` (`device_model.cpp`).
- **Task scores** (maths and coding problems, #58) are another tool: [tasks/](tasks/README.md).
- **An original that does not fit on any card alone.** In 16 bits, Qwen3-4B fits the 16 GB card and
  its file can be copied to the 6 GB machine; Qwen3-8B (about 16.4 GB) and 14B (about 28 GB) fit
  neither. Two ways: run the original layer by layer, keeping the hidden states of all chunks in
  host memory (about 1.3 GB for 128 chunks), which needs a change in the GPU model; or make the
  file once on a larger rented card. Only the reference pass is affected.
