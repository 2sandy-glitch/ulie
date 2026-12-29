# tools/golden/

**Owner:** Santhosh · **Status:** in progress (T06) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

Makes the Hugging Face reference files ("goldens") that ULIE's CPU and GPU tests compare against
(D27). Python, development only: the `ulie` binary never needs it.

| File | What it is |
|---|---|
| `models.json` | Models: Hugging Face repo, **pinned commit sha**, new-token count, which prompts keep full logits |
| `corpus.json` | Fixed prompts: ASCII, chat (rendered with the model's chat template), CJK, Tamil, emoji, whitespace runs, code, a ~260-token paragraph |
| `make_goldens.py` | Runs `transformers` on CPU, FP32, eager attention, 1 thread, deterministic algorithms; writes `tests/golden/<model>/<prompt>.safetensors` and `manifest.json` |
| `check_goldens.py` | Re-checks every manifest: file sha256, tensor names and shapes, token ids. Standard library only |
| `requirements.in` | Top-level pins |
| `requirements.txt` | Every package pinned (compiled from `requirements.in`) |

## Set up and run

Needs [uv](https://docs.astral.sh/uv/). Torch comes from the CPU wheel index. The first run
downloads Qwen3-0.6B (about 1.5 GB) into the Hugging Face cache (`~/.cache/huggingface`); the tiny
models are a few MB each. No Hugging Face token is needed: all models are public and not gated.

```sh
make goldens            # creates tools/golden/.venv if missing, writes tests/golden/, checks it
make goldens-check      # hash check only (any python3)
```

The same by hand:

```sh
uv venv --python 3.12 tools/golden/.venv
VIRTUAL_ENV=tools/golden/.venv uv pip install -r tools/golden/requirements.txt \
  --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
tools/golden/.venv/bin/python tools/golden/make_goldens.py            # all models
tools/golden/.venv/bin/python tools/golden/make_goldens.py --models tiny-qwen3 --out /tmp/g
python3 tools/golden/check_goldens.py tests/golden
```

Changing a pin: edit `requirements.in`, then

```sh
uv pip compile tools/golden/requirements.in --python-version 3.12 \
  --python-platform x86_64-manylinux_2_28 --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  --no-header --no-annotate -o tools/golden/requirements.txt
```

and regenerate the goldens (a new torch or transformers may change the last bits of the floats).
`tools/golden/.venv` is git-ignored.

## Config overrides

A `models.json` entry may carry `config_overrides`: `config.json` keys replaced before the model
is built (the script stops if one does not take). `tiny-qwen2.5-swa` uses it to put a sliding
window of 3 on layer 1 of the tiny Qwen2.5, so the window matters within the short prompts
(T37). `tiny-mistral-swa` sets `sliding_window` 3 on the tiny Mistral, which windows every
layer as transformers' Mistral does (ST6). The manifest records the overrides, and the golden test applies them to the cached
`config.json` in a scratch folder.

## What each golden file holds

One safetensors file per model and prompt. `T` = prompt tokens, `N` = new tokens, `K` = 20,
`V` = vocabulary, `H` = hidden size, `P` = kept prompt positions.

| Tensor | Dtype, shape | Meaning |
|---|---|---|
| `input_ids` | int32 [T] | Prompt token ids |
| `generated_ids` | int32 [N] | Greedy tokens; EOS does not stop generation |
| `topk_ids`, `topk_values` | int32 / f32 [N, K] | Top-20 logits at each step |
| `top2_gap` | f32 [N] | Top-1 minus top-2 logit per step |
| `logits_full` | f32 [2, V] | Full logits for steps 0 and 1 (only for the prompts listed in `models.json`) |
| `hidden.positions` | int32 [P] | Prompt positions kept: all for tiny models, first and last for Qwen3-0.6B |
| `hidden.embed` | f32 [P, H] | Token embeddings |
| `hidden.layers.NN` | f32 [P, H] | Output of decoder layer NN (residual stream), prefill pass |
| `hidden.norm` | f32 [P, H] | Output of the final RMSNorm |

Step 0 is the prefill (logits at the last prompt position); step i decodes the token from step
i-1 with the KV cache. Activations come from forward hooks, not `output_hidden_states`, so every
layer's raw output is present whatever the `transformers` version.

`manifest.json` per model records the repo and revision, model config summary, tool versions,
settings, each prompt's text or chat messages, the rendered chat template text and its arguments,
token ids, generated ids and text, every step's top-2 gap, near-tie steps (gap below 1e-3), tensor
shapes and the sha256 of every file.

Notes for the tests that read these files:

- Text prompts are encoded with `add_special_tokens=True` (Llama 3 adds BOS; Qwen adds nothing).
  The chat prompt is rendered first, then encoded with `add_special_tokens=False`.
- Chat template arguments are fixed in `corpus.json`: `add_generation_prompt=true`,
  `enable_thinking=true` (Qwen3), `date_string="26 Jul 2024"` (Llama 3 templates otherwise insert
  today's date).
- Greedy here is plain argmax. `model.generate` would also apply `generation_config.json`
  settings such as `repetition_penalty` (the tiny Qwen2.5 sets 1.05); the goldens do not.
- The tiny models have random weights and logits near 0.04, so most of their steps are near-ties
  under the absolute 1e-3 gap. CPU FP32 must still match every token; the GPU rule will skip many
  tiny-model steps. All gaps are in the manifest, so another threshold needs no regeneration.

## Review and lock (D27)

Files under `tests/golden/` are owner-locked. An agent may run `make goldens` and leave the output
uncommitted; only Santhosh commits it, after review, with `ULIE_GOLDEN_OK=1 git commit ...`
(the pre-commit hook refuses it otherwise). The flow is in
[docs/developer-guide/testing.md](../../docs/developer-guide/testing.md).

## References for models larger than RAM

`make_goldens.py --low-memory` is for one-time references (T39: Mistral-7B, 29 GB in FP32), not for the
locked goldens. The maths is the same FP32 maths:

- Linear weights stay in the checkpoint's 16-bit type, memory-mapped, and are widened to FP32 per call.
- The prompts run together, layer by layer, so each step reads the file once and not once per prompt.

On one machine its files are byte-identical to those of the normal mode (8 prompts each of tiny Qwen2.5,
Qwen3 and Llama 3.2).
