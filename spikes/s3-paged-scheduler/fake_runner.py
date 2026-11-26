"""A fake model runner that still goes through the paged KV pool.

Each token's "KV" is just the token id, written into a flat slot array at the
slot the block manager hands out. The next token is a hash of everything read
back through the block table. If a block table is wrong (two requests share a
block, a block is reused too early, recompute writes to the wrong place), the
read-back prefix differs and the output differs from the reference.
"""
from __future__ import annotations

import zlib

from engine import StepPlan


def next_token(prefix: list[int], vocab: int) -> int:
    data = ",".join(map(str, prefix)).encode()
    return zlib.crc32(data) % vocab


def reference(prompt: list[int], max_new: int, vocab: int) -> list[int]:
    seq, out = list(prompt), []
    for _ in range(max_new):
        t = next_token(seq, vocab)
        out.append(t)
        seq.append(t)
    return out


class FakeRunner:
    def __init__(self, vocab: int):
        self.vocab = vocab
        self.kv = None
        self.pool: list[int] = []

    def bind(self, kv) -> None:
        self.kv = kv
        self.pool = [-1] * (kv.num_blocks * kv.block_size)

    def execute(self, plan: StepPlan) -> dict[int, int]:
        sampled = {}
        for req, n in plan.items:
            start, end = req.num_computed, req.num_computed + n
            toks = req.all_tokens[start:end]
            for s, t in zip(self.kv.slots(req.rid, start, end), toks):
                self.pool[s] = t
            if end == req.num_tokens:          # chunk reached the end: sample
                prefix = [self.pool[s] for s in self.kv.slots(req.rid, 0, end)]
                sampled[req.rid] = next_token(prefix, self.vocab)
        return sampled


class TimedFakeRunner(FakeRunner):
    """FakeRunner plus a cost model: each step "costs" fixed_ms + per_token_ms * tokens.
    The clock is simulated (no sleeping), so the result does not depend on this
    machine. The numbers are assumptions, not measurements; they only show
    whether the scheduler turns a fixed per-step cost into batching gains."""

    def __init__(self, vocab: int, fixed_ms: float, per_token_ms: float):
        super().__init__(vocab)
        self.fixed_ms, self.per_token_ms = fixed_ms, per_token_ms
        self.sim_ms = 0.0

    def execute(self, plan: StepPlan) -> dict[int, int]:
        self.sim_ms += self.fixed_ms + self.per_token_ms * sum(n for _, n in plan.items)
        return super().execute(plan)
