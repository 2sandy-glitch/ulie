#!/usr/bin/env python3
"""Make the Hugging Face golden files for ULIE (task T06, D27).

Owner: Santhosh. Development only: the `ulie` binary never needs Python.

For every model in models.json and every prompt in corpus.json this script runs Hugging Face
`transformers` on the CPU in FP32 with eager attention and writes one safetensors file:

  input_ids         int32 [T]         prompt token ids
  generated_ids     int32 [N]         greedy new tokens (EOS does not stop generation)
  topk_ids          int32 [N, K]      top-K token ids at each generated step (K = 20)
  topk_values       f32   [N, K]      their logits
  top2_gap          f32   [N]         top-1 minus top-2 logit at each step
  logits_full       f32   [S, V]      full logits for the first S steps (selected prompts only)
  hidden.positions  int32 [P]         prompt positions kept for the activations
  hidden.embed      f32   [P, H]      token embeddings
  hidden.layers.NN  f32   [P, H]      output of decoder layer NN (residual stream)
  hidden.norm       f32   [P, H]      output of the final RMSNorm

Step 0 is the prefill (logits at the last prompt position); step i > 0 decodes the token picked
at step i-1 with the KV cache. Activations come from the prefill pass only.

Each model folder also gets manifest.json: repo, pinned revision, tool versions, dtype, prompt
text, chat template output, token ids, generated ids, near-tie steps, tensor names and shapes,
and the sha256 of every file. check_goldens.py re-verifies it.

Usage (from the repo root, with the tools venv):
  tools/golden/.venv/bin/python tools/golden/make_goldens.py [--out DIR] [--models SLUG ...]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import huggingface_hub
import numpy as np
import safetensors
import tokenizers
import torch
import transformers
from safetensors import safe_open
from safetensors.numpy import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
DEFAULT_OUT = REPO_ROOT / "tests" / "golden"
FORMAT_VERSION = 1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_determinism(threads: int) -> None:
    torch.manual_seed(0)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


class LayerRecorder:
    """Forward hooks on the embedding, every decoder layer and the final norm.

    Hooks keep the capture independent of `output_hidden_states`, whose layout differs between
    transformers versions (the last entry is post-norm, the last layer's raw output is missing).
    """

    def __init__(self, model: torch.nn.Module) -> None:
        inner = model.model
        self.layers = list(inner.layers)
        self.local = threading.local()  # one recording per prompt thread (--low-memory)
        self.handles = [inner.embed_tokens.register_forward_hook(self._hook("hidden.embed"))]
        width = max(2, len(str(len(self.layers) - 1)))
        for i, layer in enumerate(self.layers):
            name = f"hidden.layers.{i:0{width}d}"
            self.handles.append(layer.register_forward_hook(self._hook(name)))
        self.handles.append(inner.norm.register_forward_hook(self._hook("hidden.norm")))

    def _hook(self, name: str):
        def fn(_module, _inputs, output):
            out = getattr(self.local, "out", None)
            if out is None:
                return
            t = output[0] if isinstance(output, (tuple, list)) else output
            out[name] = t.detach()[0].clone()  # batch 1 -> [T, H]

        return fn

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


class WideLinear(torch.nn.Module):
    """A linear layer whose weight stays in the checkpoint's 16-bit type and is widened to FP32 for
    each call. BF16 and FP16 widen exactly, so the result is the one of an FP32 weight."""

    def __init__(self, linear: torch.nn.Linear) -> None:
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias.float()
        return torch.nn.functional.linear(x, self.weight.float(), bias)


def load_mapped(spec: dict, config, attn: str) -> torch.nn.Module:
    """The model with its linear weights memory-mapped from the checkpoint, so the system can drop
    their pages: a model larger than RAM still runs. Everything else is FP32 in memory."""
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(
            config, dtype=torch.float32, attn_implementation=attn
        )
    folder = Path(
        huggingface_hub.snapshot_download(
            spec["repo"], revision=spec["revision"], allow_patterns=["*.safetensors", "*.json"]
        )
    )
    state = {}
    index = folder / "model.safetensors.index.json"
    names = ["model.safetensors"]
    if index.exists():
        names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    for name in names:
        with safe_open(folder / name, framework="pt") as f:
            state.update({k: f.get_tensor(k) for k in f.keys()})
    linear = {n + ".weight" for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    state = {k: v if k in linear else v.float() for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if unexpected or set(missing) - {"lm_head.weight"}:
        raise SystemExit(f"[{spec['slug']}] missing {missing}, unexpected {unexpected}")
    model.tie_weights()
    # Its inverse frequencies are not in the checkpoint; compute them as from_pretrained does.
    model.model.rotary_emb = type(model.model.rotary_emb)(config=config)
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Linear):
                setattr(parent, name, WideLinear(child))
    left = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.is_meta]
    if left:
        raise SystemExit(f"[{spec['slug']}] not loaded: {left}")
    return model


class Lockstep:
    """Lets the prompts, one thread each, run layer by layer together: layer 0 for every prompt in
    order, then layer 1, and so on. Each layer's weights are then read once per step for all
    prompts, and only one thread computes at a time."""

    def __init__(self, layers, prompts: int) -> None:
        self.turn = 0
        self.prompts = prompts
        self.cond = threading.Condition()
        self.local = threading.local()
        self.failed = False
        for layer in layers:
            layer.forward = self._in_turn(layer.forward)

    def _in_turn(self, forward):
        def fn(*args, **kwargs):
            mine = self.local.calls * self.prompts + self.local.prompt
            with self.cond:
                self.cond.wait_for(lambda: self.turn == mine or self.failed)
                if self.failed:
                    raise RuntimeError("another prompt failed")
            out = forward(*args, **kwargs)
            self.local.calls += 1
            with self.cond:
                self.turn += 1
                self.cond.notify_all()
            return out

        return fn

    def run(self, fn, items: list) -> list:
        def one(i: int):
            self.local.prompt, self.local.calls = i, 0
            try:
                return fn(items[i])
            except BaseException:
                with self.cond:
                    self.failed = True
                    self.cond.notify_all()
                raise

        with ThreadPoolExecutor(self.prompts) as pool:
            return list(pool.map(one, range(len(items))))


def render_prompt(tok, prompt: dict, template_kwargs: dict) -> tuple[str, list[int], dict]:
    """Returns (text fed to the tokenizer, token ids, record for the manifest)."""
    rec: dict = {"id": prompt["id"], "kind": prompt["kind"]}
    if prompt["kind"] == "chat":
        text = tok.apply_chat_template(prompt["messages"], tokenize=False, **template_kwargs)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        rec["messages"] = prompt["messages"]
        rec["template_kwargs"] = template_kwargs
        rec["chat_template_text"] = text
        rec["add_special_tokens"] = False
    else:
        text = prompt["text"]
        ids = tok(text, add_special_tokens=True)["input_ids"]
        rec["text"] = text
        rec["add_special_tokens"] = True
    return text, list(ids), rec


@torch.inference_mode()
def run_prompt(model, recorder: LayerRecorder, ids: list[int], spec: dict, d: dict):
    n_new = spec["new_tokens"]
    k = d["top_k"]
    input_ids = torch.tensor([ids], dtype=torch.long)

    recorder.local.out = recorded = {}
    out = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    recorder.local.out = None
    cache = out.cache

    step_logits = [out.logits[0, -1].float().clone()]
    generated: list[int] = []
    for step in range(n_new):
        nxt = int(torch.argmax(step_logits[step]).item())
        generated.append(nxt)
        if step + 1 == n_new:
            break
        out = model(
            input_ids=torch.tensor([[nxt]], dtype=torch.long),
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = out.cache
        step_logits.append(out.logits[0, -1].float().clone())

    logits = torch.stack(step_logits)  # [N, V]
    top_v, top_i = torch.topk(logits, k, dim=-1)
    gap = top_v[:, 0] - top_v[:, 1]
    # argmax and topk must agree, or the recorded tokens would not be the greedy ones.
    assert top_i[:, 0].tolist() == generated, "argmax and topk disagree"

    t = len(ids)
    if spec["activation_positions"] == "all":
        positions = list(range(t))
    else:
        positions = sorted({0, t - 1})
    pos = torch.tensor(positions, dtype=torch.long)

    tensors: dict[str, np.ndarray] = {
        "input_ids": np.asarray(ids, dtype=np.int32),
        "generated_ids": np.asarray(generated, dtype=np.int32),
        "topk_ids": top_i.to(torch.int32).numpy(),
        "topk_values": top_v.numpy().astype(np.float32),
        "top2_gap": gap.numpy().astype(np.float32),
        "hidden.positions": np.asarray(positions, dtype=np.int32),
    }
    for name, h in recorded.items():
        tensors[name] = h.index_select(0, pos).float().numpy()
    near_ties = [i for i, g in enumerate(gap.tolist()) if g < d["near_tie_gap"]]
    return tensors, logits, generated, near_ties, [round(g, 6) for g in gap.tolist()]


def model_config_summary(cfg) -> dict:
    keys = [
        "architectures", "model_type", "num_hidden_layers", "hidden_size", "intermediate_size",
        "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size", "rms_norm_eps",
        "rope_theta", "rope_scaling", "rope_parameters", "tie_word_embeddings", "attention_bias",
        "bos_token_id", "eos_token_id",
    ]
    d = cfg.to_dict()
    return {k: d[k] for k in keys if k in d}


def make_model(
    spec: dict, defaults: dict, corpus: dict, out_root: Path, low_memory: bool = False
) -> dict:
    d = {**defaults, **{k: v for k, v in spec.items() if k in defaults}}
    set_determinism(d["torch_threads"])
    print(f"[{spec['slug']}] loading {spec['repo']}@{spec['revision'][:12]}", flush=True)
    tok = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"])
    # config_overrides (T37): config.json keys replaced before the model is built, e.g. a small
    # sliding window on a tiny model so the window matters within a short prompt. The test applies
    # the same overrides to the cached config.json.
    overrides = spec.get("config_overrides", {})
    config = AutoConfig.from_pretrained(spec["repo"], revision=spec["revision"], **overrides)
    for key, value in overrides.items():
        if getattr(config, key, None) != value:
            raise SystemExit(f"[{spec['slug']}] config override {key}={value!r} did not take")
    if low_memory:
        model = load_mapped(spec, config, d["attn_implementation"])
    else:
        model = AutoModelForCausalLM.from_pretrained(
            spec["repo"],
            revision=spec["revision"],
            config=config,
            dtype=torch.float32,
            attn_implementation=d["attn_implementation"],
        )
    model.eval()
    recorder = LayerRecorder(model)

    out_dir = out_root / spec["slug"]
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_rec = []
    files_rec = {}
    rendered = [render_prompt(tok, p, corpus["template_kwargs"]) for p in corpus["prompts"]]
    if low_memory:
        lockstep = Lockstep(model.model.layers, len(rendered))
        results = iter(lockstep.run(lambda r: run_prompt(model, recorder, r[1], spec, d), rendered))
    else:
        results = (run_prompt(model, recorder, r[1], spec, d) for r in rendered)
    for prompt, (_, ids, rec) in zip(corpus["prompts"], rendered):
        tensors, logits, generated, near_ties, gaps = next(results)
        if prompt["id"] in spec.get("full_logits_prompts", []):
            tensors["logits_full"] = logits[: d["full_logit_steps"]].numpy().astype(np.float32)
        fname = f"{prompt['id']}.safetensors"
        path = out_dir / fname
        # No __metadata__: safetensors writes it from a hash map, so its key order changes from
        # run to run and the file hash with it. The manifest carries that information instead.
        save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, str(path))
        path.chmod(0o644)
        digest = sha256_file(path)
        files_rec[fname] = digest
        rec.update(
            {
                "file": fname,
                "sha256": digest,
                "num_input_tokens": len(ids),
                "input_ids": ids,
                "generated_ids": generated,
                "generated_text": tok.decode(generated, skip_special_tokens=False),
                "top2_gaps": gaps,
                "near_tie_steps": near_ties,
                "tensors": {k: list(v.shape) for k, v in sorted(tensors.items())},
            }
        )
        prompts_rec.append(rec)
        print(
            f"[{spec['slug']}] {prompt['id']:<10} T={len(ids):<4} gen={generated} "
            f"near_ties={near_ties}",
            flush=True,
        )
    recorder.remove()

    manifest = {
        "format_version": FORMAT_VERSION,
        "model": spec["slug"],
        "repo": spec["repo"],
        "revision": spec["revision"],
        "family": spec["family"],
        "kind": spec["kind"],
        "config": model_config_summary(model.config),
        **({"config_overrides": overrides} if overrides else {}),
        "settings": {
            "dtype": d["dtype"],
            "device": d["device"],
            "attn_implementation": d["attn_implementation"],
            "torch_threads": d["torch_threads"],
            "deterministic_algorithms": True,
            "decoding": "greedy argmax, KV cache, EOS does not stop generation",
            "new_tokens": spec["new_tokens"],
            "top_k": d["top_k"],
            "full_logit_steps": d["full_logit_steps"],
            "full_logits_prompts": spec.get("full_logits_prompts", []),
            "activation_positions": spec["activation_positions"],
            "activations_from": "prefill pass; forward hooks on embed_tokens, each decoder layer, final norm",
            "near_tie_gap": d["near_tie_gap"],
            **({"low_memory": "weights widened to float32 per call"} if low_memory else {}),
        },
        "tools": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "safetensors": safetensors.__version__,
            "huggingface_hub": huggingface_hub.__version__,
            "numpy": np.__version__,
            "script": "tools/golden/make_goldens.py",
        },
        "generated_on": datetime.date.today().isoformat(),
        "prompts": prompts_rec,
        "files": files_rec,
    }
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    del model
    return {"slug": spec["slug"], "dir": str(out_dir)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output root (default tests/golden)")
    ap.add_argument("--models", nargs="*", help="only these slugs (default: all)")
    ap.add_argument("--models-file", type=Path, default=HERE / "models.json")
    ap.add_argument("--corpus", type=Path, default=HERE / "corpus.json")
    ap.add_argument(
        "--low-memory",
        action="store_true",
        help="for one-time references of models larger than RAM: map the 16-bit weights, widen "
        "them to FP32 per call, and run the prompts layer by layer together",
    )
    args = ap.parse_args()

    cfg = json.loads(args.models_file.read_text(encoding="utf-8"))
    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    specs = cfg["models"]
    if args.models:
        unknown = set(args.models) - {s["slug"] for s in specs}
        if unknown:
            print(f"unknown model slugs: {sorted(unknown)}", file=sys.stderr)
            return 2
        specs = [s for s in specs if s["slug"] in args.models]

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for spec in specs:
        make_model(spec, cfg["defaults"], corpus, args.out, args.low_memory)
    print(f"Golden files written under {args.out}. Next: check_goldens.py, then Santhosh reviews.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
