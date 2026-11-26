"""A Llama-layout forward pass that keeps its KV cache in a paged block pool.

It borrows the weights of a Hugging Face LlamaForCausalLM, so the same numbers
feed both the reference and this path. All requests in a step are flattened
into one token batch (varlen). Linear layers run once on the whole batch;
attention runs per request and reads K/V back through the block table.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from engine import StepPlan


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class PagedLlamaRunner:
    def __init__(self, hf_model):
        self.m = hf_model.eval()
        cfg = hf_model.config
        self.n_layers = cfg.num_hidden_layers
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.eps = cfg.rms_norm_eps
        self.dtype = next(hf_model.parameters()).dtype
        self.k_pool = self.v_pool = None
        self.kv = None

    def bind(self, kv) -> None:
        self.kv = kv
        shape = (self.n_layers, kv.num_blocks * kv.block_size, self.n_kv, self.head_dim)
        # NaN-filled so a read of a never-written slot poisons the output loudly.
        self.k_pool = torch.full(shape, float("nan"), dtype=self.dtype)
        self.v_pool = torch.full(shape, float("nan"), dtype=self.dtype)

    def _rms(self, x, w):
        var = x.float().pow(2).mean(-1, keepdim=True)
        return (w * (x.float() * torch.rsqrt(var + self.eps))).to(self.dtype)

    @torch.inference_mode()
    def execute(self, plan: StepPlan) -> dict[int, int]:
        m = self.m.model
        toks, pos, slots, spans = [], [], [], []
        for req, n in plan.items:
            s, e = req.num_computed, req.num_computed + n
            toks += req.all_tokens[s:e]
            pos += list(range(s, e))
            slots += self.kv.slots(req.rid, s, e)
            spans.append((req, len(toks) - n, len(toks), e))
        T = len(toks)
        tok_t = torch.tensor(toks)
        pos_t = torch.tensor(pos)
        slot_t = torch.tensor(slots)

        x = m.embed_tokens(tok_t)                                  # [T, H]
        cos, sin = m.rotary_emb(x[None], pos_t[None])              # [1, T, D]
        cos, sin = cos[0][:, None, :], sin[0][:, None, :]          # [T, 1, D]
        scale = self.head_dim ** -0.5
        group = self.n_heads // self.n_kv

        for li, layer in enumerate(m.layers):
            a = layer.self_attn
            h = self._rms(x, layer.input_layernorm.weight)
            q = a.q_proj(h).view(T, self.n_heads, self.head_dim)
            k = a.k_proj(h).view(T, self.n_kv, self.head_dim)
            v = a.v_proj(h).view(T, self.n_kv, self.head_dim)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            self.k_pool[li, slot_t] = k                            # write new KV
            self.v_pool[li, slot_t] = v

            out = torch.empty(T, self.n_heads, self.head_dim, dtype=self.dtype)
            for req, a0, a1, end in spans:
                ctx = torch.tensor(self.kv.slots(req.rid, 0, end))  # read via block table
                K = self.k_pool[li, ctx].repeat_interleave(group, dim=1)   # [S, Hq, D]
                V = self.v_pool[li, ctx].repeat_interleave(group, dim=1)
                qq = q[a0:a1]                                           # [n, Hq, D]
                scores = torch.einsum("nhd,shd->hns", qq, K) * scale
                qpos = pos_t[a0:a1][:, None]
                kpos = torch.arange(end)[None, :]
                scores = scores.masked_fill(kpos > qpos, float("-inf"))
                p = F.softmax(scores.float(), dim=-1).to(self.dtype)
                out[a0:a1] = torch.einsum("hns,shd->nhd", p, V)
            x = x + a.o_proj(out.reshape(T, -1))

            h = self._rms(x, layer.post_attention_layernorm.weight)
            mlp = layer.mlp
            x = x + mlp.down_proj(F.silu(mlp.gate_proj(h)) * mlp.up_proj(h))

        # Logits only for requests whose chunk reached the end of their tokens.
        sampled, last_rows, rids = {}, [], []
        for req, a0, a1, end in spans:
            if end == req.num_tokens:
                last_rows.append(a1 - 1)
                rids.append(req.rid)
        if last_rows:
            hs = self._rms(x[torch.tensor(last_rows)], m.norm.weight)
            logits = self.m.lm_head(hs).float()
            for rid, t in zip(rids, logits.argmax(-1).tolist()):
                sampled[rid] = t
        return sampled


@torch.inference_mode()
def hf_greedy(hf_model, prompt: list[int], max_new: int) -> tuple[list[int], list[float]]:
    """Reference: plain HF forward with its own KV cache, batch 1, greedy, no EOS stop.
    Also returns the top-1 minus top-2 logit gap at each step (to explain any flip)."""
    from transformers import DynamicCache
    ids = torch.tensor([prompt])
    cache = DynamicCache()
    out, gaps = [], []
    for _ in range(max_new):
        logits = hf_model(input_ids=ids, past_key_values=cache, use_cache=True).logits[0, -1].float()
        top2 = torch.topk(logits, 2).values
        gaps.append(float(top2[0] - top2[1]))
        t = int(logits.argmax())
        out.append(t)
        ids = torch.tensor([[t]])
    return out, gaps
