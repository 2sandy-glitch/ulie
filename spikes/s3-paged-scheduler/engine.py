"""Spike S3: paged KV block manager + unified token-budget scheduler (throwaway).

The design follows the vLLM V1 scheduler as described in
docs/research/domains/scheduling-and-batching.md (F3) and the block design in
docs/research/domains/memory-and-kv-cache.md (F3, F5, F9). It is a Python
sketch of logic that the real engine will write in C++.

Nothing here knows about tensors. A "runner" (paged_llama.PagedLlamaRunner or
fake_runner.FakeRunner) does the maths; it only needs the block manager's slot
mapping.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field


# --------------------------------------------------------------------------
# Request
# --------------------------------------------------------------------------
@dataclass
class Request:
    rid: int
    prompt: list[int]
    max_new_tokens: int
    arrival_step: int = 0
    output: list[int] = field(default_factory=list)
    num_computed: int = 0          # tokens whose KV is in the cache
    preemptions: int = 0
    chunks: int = 0                # how many steps carried part of the prompt
    finished: bool = False

    @property
    def all_tokens(self) -> list[int]:
        return self.prompt + self.output

    @property
    def num_tokens(self) -> int:
        return len(self.prompt) + len(self.output)


# --------------------------------------------------------------------------
# Block manager: fixed pool, block tables, ref counts, free list
# --------------------------------------------------------------------------
class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free: deque[int] = deque(range(num_blocks))
        self.ref = [0] * num_blocks
        self.tables: dict[int, list[int]] = {}

    def blocks_for(self, num_tokens: int) -> int:
        return math.ceil(num_tokens / self.block_size)

    def allocate_slots(self, rid: int, num_computed: int, num_new: int) -> bool:
        """All or nothing: grow rid's table to hold num_computed + num_new tokens."""
        table = self.tables.setdefault(rid, [])
        need = self.blocks_for(num_computed + num_new) - len(table)
        if need > len(self.free):
            return False
        for _ in range(max(need, 0)):
            b = self.free.popleft()
            assert self.ref[b] == 0, f"block {b} on free list with ref {self.ref[b]}"
            self.ref[b] = 1
            table.append(b)
        return True

    def free_request(self, rid: int) -> None:
        # Reverse order, as vLLM does, so the most specific block is reused last.
        for b in reversed(self.tables.pop(rid, [])):
            self.ref[b] -= 1
            assert self.ref[b] >= 0
            if self.ref[b] == 0:
                self.free.append(b)

    def slots(self, rid: int, start: int, end: int) -> list[int]:
        """Flat slot index (block * block_size + offset) for positions [start, end)."""
        t, bs = self.tables[rid], self.block_size
        return [t[p // bs] * bs + p % bs for p in range(start, end)]

    def num_free(self) -> int:
        return len(self.free)

    def check_invariants(self) -> None:
        owned = [b for t in self.tables.values() for b in t]
        assert len(owned) == len(set(owned)), "a block is owned twice (no sharing in this spike)"
        assert len(owned) + len(self.free) == self.num_blocks, "blocks leaked or double-freed"
        assert set(owned).isdisjoint(self.free), "a used block is on the free list"
        for b in owned:
            assert self.ref[b] == 1
        for b in self.free:
            assert self.ref[b] == 0


# --------------------------------------------------------------------------
# Scheduler: one token budget per step, running first, then waiting
# --------------------------------------------------------------------------
@dataclass
class SchedulerConfig:
    max_num_batched_tokens: int = 2048   # the per-step token budget
    max_num_seqs: int = 128
    num_blocks: int = 1024
    block_size: int = 16


@dataclass
class StepPlan:
    items: list[tuple[Request, int]]     # (request, number of tokens to compute)
    preempted: list[Request]
    step: int = -1                       # engine step (same clock as arrival_step); set by run_engine


class Scheduler:
    def __init__(self, cfg: SchedulerConfig):
        self.cfg = cfg
        self.kv = BlockManager(cfg.num_blocks, cfg.block_size)
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.stats = dict(steps=0, preemptions=0, chunked_prefill_steps=0,
                          mixed_steps=0, rejected=0, sched_seconds=0.0)

    def add(self, req: Request) -> bool:
        # Reject at the door anything that could never fit (memory F9).
        if self.kv.blocks_for(len(req.prompt) + req.max_new_tokens) > self.cfg.num_blocks:
            self.stats["rejected"] += 1
            return False
        self.waiting.append(req)
        return True

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt(self, victim: Request) -> None:
        # Recompute-style preemption: drop all KV, go to the FRONT of waiting.
        self.kv.free_request(victim.rid)
        victim.num_computed = 0
        victim.preemptions += 1
        self.waiting.appendleft(victim)
        self.stats["preemptions"] += 1

    def schedule(self) -> StepPlan:
        t0 = time.perf_counter()
        budget = self.cfg.max_num_batched_tokens
        items: list[tuple[Request, int]] = []
        preempted: list[Request] = []

        # 1. Running requests first (decodes and part-done prefills).
        i = 0
        while i < len(self.running) and budget > 0:
            req = self.running[i]
            n = min(req.num_tokens - req.num_computed, budget)
            scheduled = True
            while not self.kv.allocate_slots(req.rid, req.num_computed, n):
                # FCFS: the victim is the LAST running request. It is never one
                # already scheduled this step (those sit before index i).
                victim = self.running.pop()
                self._preempt(victim)
                preempted.append(victim)
                if victim is req:
                    scheduled = False
                    break
            if not scheduled:
                break
            items.append((req, n))
            budget -= n
            i += 1

        # 2. Waiting requests, only if nobody was preempted this step.
        if not preempted:
            while self.waiting and budget > 0 and len(self.running) < self.cfg.max_num_seqs:
                req = self.waiting[0]
                n = min(req.num_tokens - req.num_computed, budget)   # chunk if needed
                if not self.kv.allocate_slots(req.rid, req.num_computed, n):
                    if not self.kv.tables.get(req.rid):      # drop the empty table
                        self.kv.tables.pop(req.rid, None)
                    break
                self.waiting.popleft()
                self.running.append(req)
                items.append((req, n))
                budget -= n

        # Bookkeeping for the pass/fail checks.
        prefill_chunks = [(r, n) for r, n in items if r.num_computed + n < r.num_tokens]
        for r, _ in prefill_chunks:
            r.chunks += 1
        if prefill_chunks:
            self.stats["chunked_prefill_steps"] += 1
        kinds = {("decode" if n == 1 and r.num_computed == r.num_tokens - 1 else "prefill")
                 for r, n in items}
        if len(kinds) == 2:
            self.stats["mixed_steps"] += 1
        self.stats["sched_seconds"] += time.perf_counter() - t0
        return StepPlan(items, preempted)

    def update(self, plan: StepPlan, sampled: dict[int, int]) -> list[Request]:
        """Apply one step's results. sampled maps rid -> next token for requests
        whose chunk reached the end of their known tokens."""
        done = []
        for req, n in plan.items:
            req.num_computed += n
            if req.rid in sampled:
                req.output.append(sampled[req.rid])
                if len(req.output) >= req.max_new_tokens:
                    req.finished = True
        for req in [r for r, _ in plan.items if r.finished]:
            self.running.remove(req)
            self.kv.free_request(req.rid)
            done.append(req)
        self.stats["steps"] += 1
        return done


def run_engine(requests: list[Request], cfg: SchedulerConfig, runner,
               check_invariants: bool = True) -> tuple[list[Request], dict]:
    """Drive the loop: arrivals -> schedule -> runner -> update, until all done."""
    sched = Scheduler(cfg)
    runner.bind(sched.kv)
    pending = deque(sorted(requests, key=lambda r: (r.arrival_step, r.rid)))
    finished: list[Request] = []
    step = 0
    t0 = time.perf_counter()
    while pending or sched.has_work():
        while pending and pending[0].arrival_step <= step:
            sched.add(pending.popleft())
        if sched.has_work():
            plan = sched.schedule()
            plan.step = step
            if not plan.items:
                raise RuntimeError(f"step {step}: nothing scheduled; deadlock")
            sampled = runner.execute(plan)
            finished += sched.update(plan, sampled)
            if check_invariants:
                sched.kv.check_invariants()
        step += 1
    wall = time.perf_counter() - t0
    assert sched.kv.num_free() == cfg.num_blocks, "blocks leaked at the end"
    stats = dict(sched.stats, wall_seconds=wall,
                 generated_tokens=sum(len(r.output) for r in finished))
    return finished, stats
