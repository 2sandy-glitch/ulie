"""Spike S3 driver. Three checks, each prints PASS or FAIL:

  fake         scheduler + block manager stress with a fake runner (no torch needed)
  mutants      plant 4 known bugs; the fake check must catch each one (no torch needed)
  fake-speed   throughput with a fake runner and a simulated step cost (no torch needed)
  correctness  paged forward + scheduler vs Hugging Face greedy, token for token
  throughput   continuous batching vs one-request-at-a-time on the same paged path
  trace        write fuzzed traces (requests, per-step plans, expected outputs) as JSONL
               for the future C++ trace-replay suite (FR-S13); not a pass/fail check

Examples:
  python run_spike.py fake
  python run_spike.py fake-speed
  python run_spike.py correctness
  python run_spike.py correctness --hf-model HuggingFaceTB/SmolLM2-135M
  python run_spike.py throughput
  python run_spike.py all
  python run_spike.py trace --out traces/s3_seed1.jsonl
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import random
import sys
import time

from engine import Request, SchedulerConfig, run_engine


def banner(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


def env_info() -> dict:
    info = dict(date=datetime.datetime.now().isoformat(timespec="seconds"),
                python=platform.python_version(), machine=platform.machine(),
                cpus=os.cpu_count())
    try:
        with open("/proc/cpuinfo") as f:
            info["cpu"] = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except Exception:
        pass
    try:
        import torch, transformers
        info.update(torch=torch.__version__, transformers=transformers.__version__,
                    torch_threads=torch.get_num_threads())
    except ImportError:
        pass
    return info


def make_requests(rng: random.Random, n: int, vocab: int, prompt_len: tuple[int, int],
                  new_tokens: tuple[int, int], max_arrival: int) -> list[Request]:
    return [Request(rid=i,
                    prompt=[rng.randrange(vocab) for _ in range(rng.randint(*prompt_len))],
                    max_new_tokens=rng.randint(*new_tokens),
                    arrival_step=rng.randint(0, max_arrival))
            for i in range(n)]


def clone(reqs: list[Request]) -> list[Request]:
    return [Request(r.rid, list(r.prompt), r.max_new_tokens, r.arrival_step) for r in reqs]


def tight_pool(reqs: list[Request], block_size: int, slack: int) -> int:
    """Smallest pool that fits the largest request, plus `slack` blocks.
    Small slack forces preemption."""
    biggest = max(len(r.prompt) + r.max_new_tokens for r in reqs)
    return -(-biggest // block_size) + slack


# --------------------------------------------------------------------------
def check_fake(seed: int) -> bool:
    from fake_runner import FakeRunner, reference
    banner("fake: scheduler + block manager stress (fake runner through the paged pool)")
    rng = random.Random(seed)
    vocab = 50_000
    total = mismatches = preempts = chunked = mixed = 0
    rows = []
    for trial in range(40):
        bs = rng.choice([1, 2, 4, 16, 64])
        budget = rng.choice([1, 3, 8, 32, 256, 2048])
        reqs = make_requests(rng, 50, vocab, (1, 200), (1, 40), rng.choice([0, 5, 50]))
        cfg = SchedulerConfig(max_num_batched_tokens=budget, max_num_seqs=rng.choice([1, 4, 16, 128]),
                              block_size=bs, num_blocks=tight_pool(reqs, bs, rng.choice([0, 2, 10, 1000])))
        done, st = run_engine(clone(reqs), cfg, FakeRunner(vocab))
        assert len(done) == len(reqs), "a request never finished"
        bad = sum(r.output != reference(r.prompt, r.max_new_tokens, vocab) for r in done)
        total += len(done); mismatches += bad
        preempts += st["preemptions"]; chunked += st["chunked_prefill_steps"]; mixed += st["mixed_steps"]
        rows.append((trial, bs, budget, cfg.max_num_seqs, cfg.num_blocks, st["steps"], st["preemptions"], bad))
    print("trial bs budget max_seqs blocks steps preempt mismatches")
    for r in rows[:10]:
        print("  ", *r)
    print(f"   ... ({len(rows)} trials)")
    ok = mismatches == 0 and preempts > 0 and chunked > 0 and mixed > 0
    print(f"requests={total} mismatches={mismatches} preemptions={preempts} "
          f"chunked_prefill_steps={chunked} mixed_steps={mixed}")
    print("fake:", "PASS" if ok else "FAIL")
    return ok


# --------------------------------------------------------------------------
def check_mutants(seed: int) -> bool:
    """Does the test catch bugs? Plant one known bug at a time (RK-01 causes) and
    re-run a smaller fake stress. Each mutant must give a mismatch or an error."""
    import engine
    from fake_runner import FakeRunner, reference
    banner("mutants: plant known bugs, the fake stress must catch each one")
    BM, S = engine.BlockManager, engine.Scheduler
    orig = dict(slots=BM.slots, free_request=BM.free_request, preempt=S._preempt)

    def slot_wrap(self, rid, start, end):          # block index off by one at the block end
        t, bs = self.tables[rid], self.block_size  # (a pure permutation inside a block is
        return [t[min((p + 1) // bs, len(t) - 1)] * bs + p % bs   # harmless, so not used)
                for p in range(start, end)]

    def leak(self, rid):                           # forget to return blocks
        self.tables.pop(rid, None)

    def stale_computed(self, victim):              # recompute without resetting num_computed
        self.kv.free_request(victim.rid)
        victim.preemptions += 1
        self.waiting.appendleft(victim)
        self.stats["preemptions"] += 1

    def double_free(self, rid):                    # block returned to free list twice
        tbl = self.tables.pop(rid, [])
        for b in reversed(tbl):
            self.ref[b] = 0
            self.free.append(b)
        if tbl:
            self.free.append(tbl[0])

    mutants = [("block index off-by-one", BM, "slots", slot_wrap),
               ("blocks leaked on finish", BM, "free_request", leak),
               ("stale num_computed after preemption", S, "_preempt", stale_computed),
               ("double free", BM, "free_request", double_free)]
    all_caught = True
    for name, cls, attr, fn in mutants:
        setattr(cls, attr, fn)
        caught = "no"
        try:
            rng = random.Random(seed)
            for _ in range(10):
                reqs = make_requests(rng, 30, 50_000, (1, 120), (1, 30), 5)
                cfg = SchedulerConfig(32, 16, tight_pool(reqs, 4, 2), 4)
                done, _ = run_engine(clone(reqs), cfg, FakeRunner(50_000))
                if any(r.output != reference(r.prompt, r.max_new_tokens, 50_000) for r in done):
                    caught = "yes (output mismatch)"
                    break
        except Exception as e:  # noqa: BLE001  assertion, deadlock or index error
            caught = f"yes ({type(e).__name__}: {str(e)[:60]})"
        finally:
            BM.slots, BM.free_request, S._preempt = orig["slots"], orig["free_request"], orig["preempt"]
        all_caught &= caught != "no"
        print(f"  {name:38s} caught: {caught}")
    print("mutants:", "PASS" if all_caught else "FAIL")
    return all_caught


# --------------------------------------------------------------------------
def check_fake_speed(seed: int, n_req: int, fixed_ms: float, per_token_ms: float) -> bool:
    """Plan gate S3 (b): fake runner, step time = fixed + per-token cost (simulated).
    Pass: n_req requests batched give >= 3x the throughput of one at a time, and
    1 request alone under the batching config is no more than 5% slower."""
    from fake_runner import TimedFakeRunner
    banner(f"fake-speed: simulated step cost = {fixed_ms} ms + {per_token_ms} ms/token "
           f"(assumed, not measured), {n_req} requests at step 0")
    rng = random.Random(seed)
    vocab = 50_000
    reqs = make_requests(rng, n_req, vocab, (32, 128), (64, 64), 0)
    pool = tight_pool(reqs, 16, 0) * n_req
    seq_cfg = SchedulerConfig(2048, 1, pool, 16)
    cb_cfg = SchedulerConfig(512, 32, pool, 16)

    def run(rs, cfg):
        runner = TimedFakeRunner(vocab, fixed_ms, per_token_ms)
        done, st = run_engine(clone(rs), cfg, runner, check_invariants=False)
        # Host scheduler time is real and added on top of the simulated GPU time.
        total_ms = runner.sim_ms + 1000 * st["sched_seconds"]
        return st, st["generated_tokens"] / (total_ms / 1000), {r.rid: r.output for r in done}

    print(f"{'run':44s} {'steps':>5s} {'gen_tok/s(sim)':>14s} {'sched_ms/step(real)':>20s}")
    rows = {}
    for label, rs, cfg in [("sequential, max_num_seqs=1", reqs, seq_cfg),
                           (f"continuous, max_num_seqs=32, budget=512", reqs, cb_cfg),
                           ("1 request, sequential config", reqs[:1], seq_cfg),
                           ("1 request, continuous config", reqs[:1], cb_cfg)]:
        st, tps, out = run(rs, cfg)
        rows[label] = (tps, out)
        print(f"{label:44s} {st['steps']:5d} {tps:14.1f} {1000 * st['sched_seconds'] / st['steps']:20.4f}")
    (s_tps, s_out), (c_tps, c_out), (o1, _), (o2, _) = rows.values()
    speedup, single = c_tps / s_tps, (o1 - o2) / o1
    same = s_out == c_out
    print(f"speedup = {speedup:.2f}x (need >= 3x); 1-request slowdown = {100 * single:.2f}% "
          f"(need <= 5%); outputs identical: {same}")
    ok = speedup >= 3 and single <= 0.05 and same
    print("fake-speed:", "PASS" if ok else "FAIL")
    return ok


# --------------------------------------------------------------------------
def random_llama(shape: str):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    if shape == "tiny":
        cfg = LlamaConfig(vocab_size=1000, hidden_size=128, intermediate_size=256,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                          max_position_embeddings=1024, rms_norm_eps=1e-5)
    elif shape == "smollm2-135m-shape":
        # Same shapes as HuggingFaceTB/SmolLM2-135M, random weights, no download.
        cfg = LlamaConfig(vocab_size=49152, hidden_size=576, intermediate_size=1536,
                          num_hidden_layers=30, num_attention_heads=9, num_key_value_heads=3,
                          max_position_embeddings=2048, rms_norm_eps=1e-5, rope_theta=100000,
                          tie_word_embeddings=True)
    else:
        raise ValueError(shape)
    cfg._attn_implementation = "eager"
    return LlamaForCausalLM(cfg).float().eval()


def load_model(hf_model: str | None, shape: str):
    if hf_model:
        import torch
        from transformers import AutoModelForCausalLM
        return AutoModelForCausalLM.from_pretrained(hf_model, dtype=torch.float32,
                                                    attn_implementation="eager").eval(), hf_model
    return random_llama(shape), f"random LlamaConfig ({shape}, seed 0)"


def check_correctness(seed: int, hf_model: str | None, shape: str) -> bool:
    from paged_llama import PagedLlamaRunner, hf_greedy
    model, name = load_model(hf_model, shape)
    banner(f"correctness: paged + scheduler vs HF greedy, model = {name}, fp32")
    vocab = model.config.vocab_size
    rng = random.Random(seed)
    reqs = make_requests(rng, 12, vocab, (1, 90), (1, 24), 8)
    t0 = time.perf_counter()
    ref = {r.rid: hf_greedy(model, r.prompt, r.max_new_tokens) for r in reqs}
    print(f"HF reference: {len(reqs)} requests in {time.perf_counter() - t0:.1f} s")

    configs = [  # (block_size, budget, max_seqs, pool slack)
        (16, 2048, 128, 1000),   # roomy: plain continuous batching
        (16, 8,    128, 1000),   # tiny budget: every prompt chunked, mixed steps
        (4,  32,   128, 2),      # tight pool: preemption + recompute
        (64, 16,   4,   0),      # big blocks, few slots, tightest pool
        (1,  5,    128, 3),      # block size 1, odd budget
    ]
    all_ok, any_pre, any_chunk = True, False, False
    print("block budget max_seqs blocks | steps preempt chunk_steps mixed | exact/12  min_gap_at_flip")
    for bs, budget, ms, slack in configs:
        cfg = SchedulerConfig(budget, ms, tight_pool(reqs, bs, slack), bs)
        done, st = run_engine(clone(reqs), cfg, PagedLlamaRunner(model))
        exact, flips = 0, []
        for r in done:
            want, gaps = ref[r.rid]
            if r.output == want:
                exact += 1
            else:
                i = next(k for k, (a, b) in enumerate(zip(r.output, want)) if a != b)
                flips.append((r.rid, i, gaps[i]))
        any_pre |= st["preemptions"] > 0
        any_chunk |= st["chunked_prefill_steps"] > 0
        all_ok &= exact == len(reqs)
        gap = f"{min(f[2] for f in flips):.2e}" if flips else "-"
        print(f"{bs:5d} {budget:6d} {ms:8d} {cfg.num_blocks:6d} | {st['steps']:5d} {st['preemptions']:7d} "
              f"{st['chunked_prefill_steps']:11d} {st['mixed_steps']:5d} | {exact:3d}/{len(reqs)}  {gap}")
        for rid, i, g in flips:
            print(f"      request {rid}: first different token at output index {i}, HF top1-top2 gap {g:.3e}")
    ok = all_ok and any_pre and any_chunk
    print("correctness:", "PASS" if ok else "FAIL")
    return ok


# --------------------------------------------------------------------------
def check_throughput(seed: int, hf_model: str | None, shape: str, n_req: int) -> bool:
    from paged_llama import PagedLlamaRunner, hf_greedy
    model, name = load_model(hf_model, shape)
    banner(f"throughput: model = {name}, fp32, {n_req} requests all arriving at step 0")
    rng = random.Random(seed)
    reqs = make_requests(rng, n_req, model.config.vocab_size, (32, 128), (64, 64), 0)
    pool = tight_pool(reqs, 16, 0) * n_req  # roomy: no preemption in this test

    results = {}
    for label, cfg in [
        ("sequential (max_num_seqs=1)", SchedulerConfig(2048, 1, pool, 16)),
        ("continuous (max_num_seqs=32, budget=512)", SchedulerConfig(512, 32, pool, 16)),
    ]:
        done, st = run_engine(clone(reqs), cfg, PagedLlamaRunner(model), check_invariants=False)
        tps = st["generated_tokens"] / st["wall_seconds"]
        results[label] = (st, tps, {r.rid: r.output for r in done})
        print(f"{label:42s} steps={st['steps']:5d} wall={st['wall_seconds']:7.1f} s "
              f"gen_tok/s={tps:7.1f} sched_ms/step={1000 * st['sched_seconds'] / st['steps']:.3f}")
    t0 = time.perf_counter()
    n_ref = min(4, n_req)
    for r in reqs[:n_ref]:
        hf_greedy(model, r.prompt, r.max_new_tokens)
    hf_tps = n_ref * 64 / (time.perf_counter() - t0)
    print(f"{'HF batch-1 with HF KV cache (first ' + str(n_ref) + ' reqs, context only)':42s} gen_tok/s={hf_tps:7.1f}")

    (seq_st, seq_tps, seq_out), (cb_st, cb_tps, cb_out) = results.values()
    same = seq_out == cb_out
    speedup = cb_tps / seq_tps
    print(f"speedup continuous/sequential = {speedup:.2f}x ; outputs identical across the two runs: {same}")
    ok = speedup >= 1.5 and same
    print("throughput:", "PASS" if ok else "FAIL")
    return ok


def write_trace(seed: int, out: str, n_traces: int = 5) -> None:
    """One JSON object per line. kind=config/request/step/result. A C++ replayer
    feeds the requests to its own scheduler and compares step plans and outputs.
    Step rows: `step` counts executed steps only; `engine_step` is the loop clock
    that `arrival_step` uses (steps with no work are skipped, so they can differ)."""
    from fake_runner import FakeRunner
    banner(f"trace: writing {n_traces} fuzzed traces to {out}")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    rng = random.Random(seed)
    vocab = 50_000

    class Recorder(FakeRunner):
        def __init__(self, v):
            super().__init__(v)
            self.steps = []

        def execute(self, plan):
            self.steps.append(dict(engine_step=plan.step, items=[[r.rid, r.num_computed, n] for r, n in plan.items],
                                   preempted=[r.rid for r in plan.preempted]))
            return super().execute(plan)

    lines = 0
    with open(out, "w") as f:
        for t in range(n_traces):
            bs = rng.choice([1, 4, 16])
            reqs = make_requests(rng, 20, vocab, (1, 100), (1, 20), 10)
            cfg = SchedulerConfig(rng.choice([8, 32, 256]), rng.choice([4, 16]),
                                  tight_pool(reqs, bs, rng.choice([1, 4, 100])), bs)
            rec = Recorder(vocab)
            done, st = run_engine(clone(reqs), cfg, rec)
            rows = [dict(kind="config", trace=t, fake_vocab=vocab, **cfg.__dict__)]
            rows += [dict(kind="request", trace=t, rid=r.rid, prompt=r.prompt,
                          max_new_tokens=r.max_new_tokens, arrival_step=r.arrival_step) for r in reqs]
            rows += [dict(kind="step", trace=t, step=i, **s) for i, s in enumerate(rec.steps)]
            rows += [dict(kind="result", trace=t, rid=r.rid, output=r.output,
                          preemptions=r.preemptions) for r in sorted(done, key=lambda r: r.rid)]
            for row in rows:
                f.write(json.dumps(row) + "\n")
            lines += len(rows)
            print(f"  trace {t}: block_size={bs} budget={cfg.max_num_batched_tokens} "
                  f"blocks={cfg.num_blocks} steps={st['steps']} preemptions={st['preemptions']}")
    print(f"wrote {lines} lines")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["fake", "mutants", "fake-speed", "correctness", "throughput", "trace", "all"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hf-model", default=None, help="e.g. HuggingFaceTB/SmolLM2-135M (downloads)")
    ap.add_argument("--shape", default=None, help="random model shape: tiny | smollm2-135m-shape")
    ap.add_argument("--requests", type=int, default=32, help="throughput: number of requests (fake-speed always uses 32, the gate value)")
    ap.add_argument("--fixed-ms", type=float, default=5.0, help="fake-speed: fixed cost per step")
    ap.add_argument("--per-token-ms", type=float, default=0.02, help="fake-speed: cost per token")
    ap.add_argument("--out", default="traces/s3_seed1.jsonl", help="trace: output file")
    ap.add_argument("--json", default=None, help="also write the env + verdicts here")
    a = ap.parse_args()

    print("env:", json.dumps(env_info()))
    if a.check == "trace":
        write_trace(a.seed, a.out)
        return 0
    verdicts = {}
    if a.check in ("fake", "all"):
        verdicts["fake"] = check_fake(a.seed)
    if a.check in ("mutants", "all"):
        verdicts["mutants"] = check_mutants(a.seed)
    if a.check in ("fake-speed", "all"):
        # The gate fixes 32 requests; --requests only sizes the throughput check.
        verdicts["fake-speed"] = check_fake_speed(a.seed, 32, a.fixed_ms, a.per_token_ms)
    if a.check in ("correctness", "all"):
        verdicts["correctness"] = check_correctness(a.seed, a.hf_model, a.shape or "tiny")
    if a.check in ("throughput", "all"):
        verdicts["throughput"] = check_throughput(a.seed, a.hf_model, a.shape or "smollm2-135m-shape", a.requests)
    print("\nverdicts:", verdicts)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(env=env_info(), verdicts=verdicts), f, indent=2)
    return 0 if all(verdicts.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
