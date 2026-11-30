# Speculative decoding

| Field | Value |
|---|---|
| Topic | Speculative decoding: draft models, n-gram / prompt lookup, Medusa, EAGLE-1/2/3, MTP |
| Date | 2026-11-25 |
| ULIE status | Deferred to Phase 5; the seam (k-token steps with rollback) is built in v1 ([ADR-0017](../../../adr/0017-token-budget-step-scheduler.md)) |
| Related notes | [scheduling-and-batching](../../domains/scheduling-and-batching.md), [recommended-stack](../../recommended-stack.md) |

## 1. Plain-English summary

- **Decoding one token at a time is slow because of memory traffic, not maths.** Each step reads all the
  weights to produce one token per sequence. The GPU spends most of its time waiting on memory.
- **Speculative decoding guesses several tokens cheaply, then checks them all in one big-model pass.**
  Checking k+1 tokens costs about the same as producing one, because the weights are read once.
- **The output is the same as without speculation** (greedy: identical tokens; sampling: identical
  distribution), as long as the check uses the correct rejection-sampling rule.
- **Guessers differ in cost and quality.** n-gram / prompt lookup is free but only works on repetitive
  text. A small draft model is general but costs real time. Medusa, EAGLE and MTP heads are tiny,
  trained extras that sit on top of the big model.
- **The key number is the acceptance rate (alpha).** Speedup depends on alpha, the number of drafted
  tokens k, and how cheap the draft is (c).
- **It helps most at low batch size.** At high batch the GPU is already busy with maths, so extra
  verified tokens are no longer free and the speedup shrinks or goes negative.
- **EAGLE-3 is the strongest general method in 2026 engines**; n-gram / suffix methods remain the best
  zero-training option for code editing, RAG and agent loops that copy text.
- **For ULIE:** n-gram first (pure CPU logic, testable without a GPU), EAGLE-3 later, both in Phase 5.

**Everyday analogy.** A senior editor (big model) and a fast junior writer (draft). The junior writes
the next four words. The editor reads all four at once and keeps the words up to the first mistake,
then writes the correct word there herself. Reading four words takes the editor about as long as
writing one, so whenever the junior is mostly right, the pair finishes faster than the editor alone.

## 2. The problem it solves

Decode is **memory-bandwidth bound**. Lower bound on time per decode step at batch 1:

```
t_step  >=  bytes_of_weights / memory_bandwidth
```

| Model (FP16) | Weight bytes | GPU | Bandwidth | Floor per token | Ceiling tok/s (batch 1) |
|---|---|---|---|---|---|
| Qwen2.5-1.5B (1.54B params) | ~3.1 GB | T4 | 320 GB/s | ~9.7 ms | ~100 |
| Llama-3.1-8B (8.0B params) | ~16 GB | L4 | 300 GB/s | ~53 ms | ~19 |
| Llama-3.1-8B | ~16 GB | H100 SXM | 3,350 GB/s | ~4.8 ms | ~210 |

Bandwidth values are vendor datasheet figures (T4 320 GB/s, L4 300 GB/s, H100 SXM 3.35 TB/s; from
memory, unverified on 2026-11-25). At batch 1 the T4 does ~65 TFLOPS FP16 but needs only
~2 x 1.54e9 = 3.1 GFLOP per token: under 0.1% use of compute. Speculative decoding turns that idle
compute into extra tokens per weight read.

What it costs:
- **Memory:** draft weights (0.5B draft = ~1 GB FP16; an EAGLE head for 8B = ~0.5-1 GB) plus KV slots
  for k extra positions per sequence (and a draft KV cache for draft-model methods).
- **Latency:** inter-token latency (ITL / TPOT) drops 1.5-3x at low load. Time to first token does not
  improve (prefill is already parallel).
- **Throughput:** at high batch, extra verify work can lower total tokens/s (see section 7).

## 3. How it works, step by step

```
 step n                                     big model: ONE forward pass over k+1 positions
 ------                                     -------------------------------------------
 context: "The cat sat on the"              input : [the] d1 d2 d3 d4
 draft  : d1="mat" d2="and" d3="slept" d4="."
                                            output: p0   p1  p2  p3  p4   (5 distributions)
 verify left to right:
   d1 "mat"   vs p0  -> accept
   d2 "and"   vs p1  -> accept
   d3 "slept" vs p2  -> REJECT -> sample a fix-up token from p2' (e.g. "purred")
   d4 dropped (and its KV rolled back)
 emitted this step: "mat and purred"   (3 tokens for 1 big-model pass)
 if all k accepted: also take a free "bonus" token from p4
```

### 3.1 The verification rule (Leviathan et al. 2023; Chen et al. 2023)

Let `q(x)` be the draft probability and `p(x)` the target probability at one position.

- Draft token `x ~ q`. **Accept** with probability `min(1, p(x) / q(x))`.
- On reject, sample the replacement from the **residual** `p'(x) = norm(max(0, p(x) - q(x)))`.
- Proven result: the emitted token is distributed exactly as `p`. So quality is unchanged.
- **Greedy case:** accept iff `x == argmax p`. On reject emit `argmax p`.
- **Per-position acceptance:** `alpha = sum_x min(p(x), q(x)) = 1 - TV(p, q)`.

### 3.2 Expected tokens and speedup

Assume each draft token is accepted independently with probability alpha (a simplification; real
acceptance falls with depth). With k drafted tokens:

```
E[tokens per step] = (1 - alpha^(k+1)) / (1 - alpha)          (includes fix-up / bonus token)
cost per step      = k * c * T  +  T_verify(k+1)  ~=  (k*c + 1) * T     (memory-bound regime)
speedup            = E[tokens] / (k*c + 1)
```

`T` = one target decode step; `c` = draft step cost / target step cost. For n-gram, c ~= 0.

### 3.3 Worked example: Qwen2.5-1.5B-Instruct on a T4, draft Qwen2.5-0.5B-Instruct

Both share the Qwen2.5 tokenizer (vocab 151,936), so token ids line up.

- Target bytes ~3.1 GB, draft ~1.0 GB, so by bandwidth `c ~= 1.0 / 3.1 = 0.32`. In practice small
  models pay launch and sampling overhead too, so measured c is often 0.4-0.5 (estimate, unverified).
- Suppose alpha = 0.7 on chat text.

| k | E[tokens] = (1-0.7^(k+1))/0.3 | cost (c=0.32) | speedup c=0.32 | speedup c=0.5 |
|---|---|---|---|---|
| 1 | 1.70 | 1.32 | **1.29x** | **1.13x** |
| 2 | 2.19 | 1.64 | **1.34x** (best) | 1.10x |
| 3 | 2.53 | 1.96 | 1.29x | 1.01x |
| 4 | 2.77 | 2.28 | 1.22x | 0.92x (slower!) |

Lessons from the numbers:
- A 0.5B draft for a 1.5B target is a **poor ratio** (draft is a third of the target). Draft models
  shine at 1:10 or better (e.g. Llama-3.2-1B drafting for Llama-3.1-70B).
- If alpha rises to 0.8 (code, structured output), best is k=3 at 1.51x (c=0.32).
- A cheap EAGLE-style head (c ~= 0.05) with alpha = 0.8 and k = 5 gives
  E = (1-0.8^6)/0.2 = 3.69 tokens for cost 1.25, i.e. **~2.95x**. This is why EAGLE wins.
- Watch the LM head: for Qwen2.5-1.5B, `151,936 x 1,536 x 2 B = 0.47 GB`, ~15% of all weights. Any
  draft that runs the full-vocab LM head per draft step pays that each time. EAGLE-3 checkpoints use a
  smaller draft vocabulary to avoid it (seen as `draft_vocab_size` in EAGLE-3 configs; unverified
  across all checkpoints).

### 3.4 The guessers

| Method | Where drafts come from | Training | c | Typical alpha / accept length |
|---|---|---|---|---|
| Draft model | Small LLM of the same family | None (needs same tokenizer) | 0.05-0.5 | alpha 0.6-0.8 |
| n-gram / prompt lookup | Match the last n tokens in prompt + output, copy what followed | None | ~0 (CPU) | High on copy-heavy text, ~0 on fresh prose |
| Suffix decoding | Suffix tree over this and past requests' outputs | None | ~0 (CPU) | Good for repeated agent loops |
| Medusa | K extra heads on the last hidden state, each predicts token t+i; tree of candidates | Train heads (Medusa-1) or jointly (Medusa-2) | small | 2-3 accepted / step |
| EAGLE-1 | One decoder layer predicts the next *feature* (hidden state) from features + shifted tokens | Train ~1 layer | ~0.05 | ~3-4 tokens / step |
| EAGLE-2 | EAGLE-1 + **dynamic draft tree** using draft confidence | Same as EAGLE-1 | ~0.05 | Higher |
| EAGLE-3 | Drops feature regression; fuses low/mid/high layer features; "training-time test" so it learns on its own outputs; scales with data | Train ~1 layer | ~0.05 | Highest of the three |
| MTP | Model was pre-trained with extra next-next-token modules (DeepSeek-V3, Qwen3-Next-style, etc.) | Comes with the model | small | DeepSeek-V3: 2nd-token accept 85-90% |

Trees: instead of one chain of k tokens, draft a tree (top-k at each depth) and verify all branches in
one pass using a **tree attention mask**. More candidates, higher accept length, more verify compute.

## 4. Key papers and history

| Year | Paper | Idea |
|---|---|---|
| 2018 | Stern et al., Blockwise Parallel Decoding | Extra heads predict future tokens; verify with the main model |
| 2022/23 | Leviathan, Kalman, Matias, "Fast Inference from Transformers via Speculative Decoding" (ICML 2023) | Draft model + rejection rule that keeps the target distribution exact; 2-3x on T5-XXL |
| 2023 | Chen et al. (DeepMind), "Accelerating LLM Decoding with Speculative Sampling" | Same idea, independently; 2-2.5x on Chinchilla 70B |
| 2023 | SpecInfer (Miao et al.) | Token-tree verification with tree attention |
| 2023 | Prompt Lookup Decoding (Saxena, GitHub) | Draft by copying n-grams from the prompt; no model |
| 2023/24 | Lookahead Decoding (Fu et al.) | Jacobi iteration builds an n-gram pool on the fly |
| 2023/24 | REST (He et al.) | Retrieve drafts from a datastore |
| 2024 | Medusa (Cai et al.) | Multiple decoding heads + tree; Medusa-1 >2.2x, Medusa-2 2.3-3.6x |
| 2024 | EAGLE (Li et al., ICML 2024) | Feature-level autoregressive head; 2.7-3.5x latency on LLaMA2-Chat 70B |
| 2024 | EAGLE-2 (EMNLP 2024) | Context-aware dynamic draft tree; 3.05-4.26x, 20-40% over EAGLE-1 |
| 2024 | Gloeckle et al. (Meta), multi-token prediction | Train models to predict several future tokens |
| 2024 | DeepSeek-V3 report | MTP module used for speculation; 85-90% 2nd-token accept, ~1.8x TPS |
| 2024/25 | SuffixDecoding (Oliaro et al.) | Suffix trees over past outputs; aimed at agents |
| 2025 | EAGLE-3 (Li et al.) | Multi-layer feature fusion + training-time test; up to 6.5x, ~1.4x over EAGLE-2; 1.38x throughput at batch 64 in SGLang |
| 2025-26 | DFlash, PARD, UNO and others (engine docs) | Parallel / block drafting in one pass; newest methods appearing in vLLM, SGLang, TRT-LLM docs (not reviewed here) |

## 5. How engines implement it

| Engine | Methods (2026-11) | How you turn it on | Notes |
|---|---|---|---|
| vLLM | draft model, n-gram (incl. `ngram_gpu`), suffix, EAGLE, EAGLE-3, MTP, DFlash and others; dynamic speculation; per-request acceptance metrics | `--speculative-config '{"method":"eagle3","model":"...","num_speculative_tokens":3}'`; n-gram uses `prompt_lookup_min/max` | Speculation lives in the V1 scheduler as draft tokens in the per-step `{req: num_tokens}` plan; PP composability limited in older versions; does not promise bit-stable logprobs |
| SGLang | EAGLE (EAGLE-2), EAGLE3, MTP, STANDALONE (draft model), NGRAM (CUDA), DFLASH, UNO | `--speculative-algorithm EAGLE3 --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4` | Tree drafting via topk; overlap scheduler only with topk=1; docs table: Llama-3.1-8B on 1xH100, MT-Bench, 158 -> 244 (EAGLE-2) -> 373 tok/s (EAGLE-3) |
| TensorRT-LLM | Draft/target, EAGLE-3 (optional dynamic tree), MTP, PARD, DFlash, suffix automaton (SA), NGram (deprecated, removal Jan 2027) | LLM API config classes: `Eagle3DecodingConfig`, `MTPDecodingConfig`, `DraftTargetDecodingConfig`, ... | PyTorch backend: only Eagle3 among EAGLE versions; dynamic trees exclude sliding-window and MLA models |
| llama.cpp | Draft model, EAGLE-3, DFlash, several n-gram types (`ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache`) | `llama-server -m big.gguf -md small.gguf --spec-draft-n-max 8`; `--spec-type ngram-simple` | Works on CPU; n-gram pool can be shared across slots (`ngram-mod`) |
| LMDeploy | EAGLE-3, DeepSeek MTP (experimental) | `lmdeploy serve api_server ... --backend pytorch --speculative-algorithm eagle3 --speculative-draft-model <path> --speculative-num-draft-tokens 3` | Documented on the PyTorch backend only; TurboMind support not stated |
| HF Transformers | Assisted generation (draft model), prompt lookup, universal assisted generation (different tokenizers) | `generate(..., assistant_model=draft)` or `prompt_lookup_num_tokens=10` | Best for learning; batch size 1 |

Source pointers (where to read code): vLLM `vllm/v1/spec_decode/` (proposers: `ngram_proposer.py`,
`eagle.py`, ...) and `vllm/v1/sample/rejection_sampler.py`; SGLang `python/sglang/srt/speculative/`
(`eagle_worker.py`, `ngram_worker.py`); llama.cpp `common/speculative.cpp`, `common/ngram-*`;
TensorRT-LLM `tensorrt_llm/_torch/speculative/` (paths from memory of the repos; unverified on
2026-11-25, check before citing line numbers).

**Main differences.** vLLM treats drafts as extra tokens in its token-budget step and keeps one
rejection sampler; SGLang leans on EAGLE trees and pairs them with CUDA graphs; TRT-LLM has the
widest set of NVIDIA-tuned kernels but more restrictions per method; llama.cpp is the only one that is
practical on CPU and the easiest to read for n-gram drafting.

## 6. Hardware and model requirements / limits

- **Same tokenizer** for draft and target (or a translation layer such as HF "universal assisted
  generation"). Different vocab = near-zero acceptance.
- **Trained heads are per model.** An EAGLE-3 head for Llama-3.1-8B-Instruct is useless on Qwen. Check
  that a head exists (e.g. `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`) or plan to train one.
- **MTP needs a model that ships MTP layers** (DeepSeek-V3/R1 family and some newer MoE models).
- **Memory:** draft weights + draft KV + k extra target KV slots per sequence. On a 15 GB T4 serving a
  1.5B FP16 model this is fine; on a full GPU it lowers max batch.
- **Attention kernel must accept query length > 1 in decode** (k+1 per sequence; with trees, a custom
  mask). Plain "one query per sequence" decode kernels do not work.
- **CUDA graphs** must be captured per (batch, k+1) shape; dynamic trees make shapes vary.
- **Sampling:** exact methods are lossless for greedy and temperature sampling. Penalties, grammar
  constraints and logit processors must be applied identically to every verified position.
- **CPU:** works (llama.cpp), but CPU decode at batch 1 is also memory bound, so the same maths holds;
  draft cost c is usually higher on CPU because small-matrix overhead dominates.

## 7. Measured gains and when it does NOT help

| Result | Conditions | Source |
|---|---|---|
| 2-3x | T5-XXL, draft T5-small, batch 1 | Leviathan et al. 2023 |
| 2-2.5x | Chinchilla 70B, distributed, batch 1 | Chen et al. 2023 |
| >2.2x (M-1), 2.3-3.6x (M-2) | Vicuna/Zephyr models | Medusa paper |
| 2.7-3.5x latency | LLaMA2-Chat 70B | EAGLE paper |
| 3.05-4.26x | 3 model series, 6 tasks | EAGLE-2 paper |
| up to 6.5x; 1.38x throughput at bs=64 | EAGLE-3, SGLang | EAGLE-3 paper |
| 158 -> 373 tok/s (2.36x) | Llama-3.1-8B, MT-Bench, 1x H100, EAGLE-3 | SGLang docs |
| ~1.8x TPS | DeepSeek-V3 MTP, 85-90% 2nd-token accept | DeepSeek-V3 report |
| up to +60% output throughput | DeepSeek-V3 MTP in SGLang | LMSYS blog (secondary to the paper) |
| 1.25-2.11x (random), 1.36-1.80x (ShareGPT); shrinks as concurrency rises | DeepSeek-V3 MTP, SGLang, AMD MI300X | AMD ROCm blog |

**When it does not help (or hurts):**
- **High batch / high QPS.** Compute becomes the limit; verifying k+1 tokens per sequence multiplies
  FLOPs. vLLM's own docs rate gains by QPS regime and advise measuring.
- **Low acceptance:** creative sampling at high temperature, a mismatched draft, a draft not tuned for
  the chat template, multilingual text the draft never saw.
- **Expensive draft relative to target** (section 3.3: 0.5B vs 1.5B, k=4, c=0.5 is *slower*).
- **n-gram on fresh prose:** few matches, so it adds overhead for nothing (keep `min` match lengths).
- **Prefill-heavy workloads** (long prompts, short answers): speculation only speeds up decode.
- **Very short outputs:** setup costs dominate.

## 8. Pitfalls and common bugs

1. **Wrong rejection rule.** Using `p(x) > threshold` or "accept if same argmax" while sampling breaks
   the distribution. Test it statistically (exercise 5).
2. **Forgetting the bonus token** when all k are accepted (lose ~1 token per step), or emitting it
   twice.
3. **KV rollback bugs.** Rejected positions must be "un-computed": reset `num_computed_tokens`, free
   blocks that now hold only rejected tokens, and never insert them into the prefix cache.
4. **Draft KV out of sync** with the target after a rejection (draft-model and EAGLE methods).
5. **Stop conditions:** an EOS or stop string inside the accepted run must cut the output there;
   `max_tokens` must not be exceeded by a bonus token.
6. **Penalties / grammar applied once per step** instead of per position, so later positions see stale
   history.
7. **Streaming:** several tokens arrive at once; detokeniser must handle partial UTF-8 across them.
8. **Non-determinism:** batched verification changes floating-point reduction order, so logprobs can
   differ slightly from non-speculative runs (vLLM says so openly). Do not test bit equality across
   modes; test greedy token equality on a tolerant model + distribution tests.
9. **Tokenizer mismatch** hidden by matching vocab sizes but different merges or special tokens.
10. **Benchmark traps:** reporting batch-1 speedup as if it were throughput; measuring on MT-Bench
    only; ignoring acceptance length per request.

## 9. How ULIE should do it

**Milestone:** Phase 5 (after v1), as already set in [architecture](../../../design-history/architecture.md)
section 4 and [feasibility](../../feasibility.md). The v1 work is only the seam: k-token steps with
rollback ([ADR-0017](../../../adr/0017-token-budget-step-scheduler.md)). Order: **n-gram first,
EAGLE-3 later** ([recommended-stack](../../recommended-stack.md) row "Speculative decoding").

```
            engine thread (one owner, no locks; ADR-0017, D17)
 +-------------------------------------------------------------------+
 | Scheduler.schedule()                                              |
 |   for each running req: ask Proposer for drafts (k_i <= k_max)    |
 |   num_new_tokens = 1 + k_i   (counted in the token budget)        |
 |   KvManager.allocate_slots(req, 1 + k_i)          (ADR-0016)      |
 +-----------------------------+-------------------------------------+
                               | StepPlan {seqs: id, num_new_tokens, draft_ids}
                               v
 | Executor -> ModelRunner: one forward, q_len = 1+k_i per seq       |
 |   paged attention with q_len>1 (causal within the draft)          |
 |   RejectionSampler(p, q or greedy, drafts) -> accepted n_i + 1    |
 +-----------------------------+-------------------------------------+
                               | StepResult {accepted tokens, n_i}
                               v
 | Scheduler.update(): num_computed += n_i + 1; KvManager.truncate() |
 |   prefix index: insert only blocks of accepted tokens             |
 |   metrics: spec_draft_tokens, spec_accepted_tokens, accept length |
 +-------------------------------------------------------------------+
```

Design points, tied to decisions:
- **`Proposer` interface** (registry pattern, D14 / architecture goal 6): `NgramProposer` (CPU,
  ~200 lines, prompt-lookup with `min_n..max_n`), later `DraftModelProposer` and `Eagle3Proposer`.
  Signature sketch: `propose(const RequestState&, int k_max) -> std::vector<int32_t>`.
- **`ScheduledSeq` gains `std::vector<int32_t> draft_tokens`.** `num_new_tokens` already means
  "prompt chunk, 1, or draft length" ([architecture](../../../design-history/architecture.md) section 6 structs).
- **Rejection sampler** is an op in the ops registry with a **CPU reference** (D10). Greedy first,
  then the exact `min(1, p/q)` + residual rule. Fused CUDA kernel only after the CPU one passes the
  statistical test.
- **Rollback** = `KvManager::truncate(req, new_len)`: frees tail blocks, never touches shared prefix
  blocks (refcounts, [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md)).
- **Testing** ([ADR-0021](../../../adr/0021-testing-and-benchmarking-approach.md)): the whole n-gram
  path can be tested on the laptop with the `FakeExecutor` and trace replay; greedy output with
  speculation on must equal greedy output with it off on Qwen3-0.6B (D14 first target).
- **Metrics** ([ADR-0019](../../../adr/0019-observability-metrics-and-profiling-markers.md)): draft
  tokens, accepted tokens, mean acceptance length, per-position accept rate.
- **Policy:** turn speculation off automatically above a batch-size threshold (simple version of
  "dynamic speculation"); expose `k_max` in YAML config (D18).
- **EAGLE-3 later** needs: hidden states from chosen layers exported by the model runner, the draft
  layer in the model registry, a reduced draft vocab mapping, and CUDA-graph buckets for (batch, k+1).
  Depends on FlashInfer-or-own attention with q_len>1 on sm75 (spike S1, unverified).
- **Benchmarks** against vLLM and llama.cpp with the same draft method (D20), at batch 1, 8 and 32.

## 10. Hands-on exercises

**E1. Acceptance maths in Python (CPU, 10 minutes).**
```python
import numpy as np
def speedup(alpha, k, c): return (1-alpha**(k+1))/(1-alpha) / (k*c+1)
for c in (0.0, 0.05, 0.32, 0.5):
    best = max((speedup(a, k, c), k) for a in [0.7] for k in range(1, 9))
    print(c, best)
# Then simulate: draw accepts with prob alpha until first reject, average tokens per step,
# and check it matches (1-alpha^(k+1))/(1-alpha).
```

**E2. Prompt lookup vs plain decode on CPU (HF Transformers).**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install transformers
```
```python
from transformers import AutoTokenizer, AutoModelForCausalLM; import time
m = "Qwen/Qwen2.5-0.5B-Instruct"; tok = AutoTokenizer.from_pretrained(m)
model = AutoModelForCausalLM.from_pretrained(m)
code = open("some_file.py").read()
msgs = [{"role":"user","content":"Rename variable x to count in this code:\n"+code}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
for kw in ({}, {"prompt_lookup_num_tokens": 10}):
    t=time.time(); out=model.generate(ids, max_new_tokens=200, do_sample=False, **kw)
    print(kw, (out.shape[1]-ids.shape[1])/(time.time()-t), "tok/s")
```
Repeat with a "write a poem" prompt and watch the gain vanish.

**E3. Draft model on a Kaggle T4.** Target `Qwen/Qwen2.5-1.5B-Instruct`, draft
`Qwen/Qwen2.5-0.5B-Instruct`, both `torch_dtype=torch.float16, device_map="cuda"`. Call
`model.generate(ids, assistant_model=draft, do_sample=False, max_new_tokens=256)`. Compare tok/s
with/without; then try target `Qwen2.5-3B` or `7B` (4-bit via bitsandbytes if needed) to see the
draft:target ratio effect from section 3.3.

**E4. llama.cpp on CPU (draft model and n-gram).**
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && cmake -B build && cmake --build build -j6
# GGUFs: Qwen2.5-1.5B-Instruct Q4_K_M (target) and Qwen2.5-0.5B-Instruct Q4_K_M (draft)
./build/bin/llama-server -m qwen2.5-1.5b-q4_k_m.gguf -md qwen2.5-0.5b-q4_k_m.gguf --spec-draft-n-max 4
./build/bin/llama-server -m qwen2.5-1.5b-q4_k_m.gguf --spec-type ngram-simple --spec-draft-n-max 16
```
Send the same request to each; read the server log's draft/accept counters. Flag names change
often: confirm with `llama-server --help | grep -i spec`.

**E5. Write and test a rejection sampler (CPU, the ULIE CPU reference in miniature).**
```python
import numpy as np; rng = np.random.default_rng(0)
V=8; p=rng.dirichlet(np.ones(V)); q=rng.dirichlet(np.ones(V))
def step():
    x = rng.choice(V, p=q)
    if rng.random() < min(1, p[x]/q[x]): return x
    r = np.maximum(p-q, 0); return rng.choice(V, p=r/r.sum())
counts = np.bincount([step() for _ in range(200_000)], minlength=V)/200_000
print(np.abs(counts-p).max())   # should be ~1e-3; also check alpha = np.minimum(p,q).sum()
```
Then break it (e.g. resample from `p` instead of the residual) and see the test fail.

## 11. Quiz

1. Why does verifying k+1 tokens cost about the same as decoding one token at batch 1?
2. With alpha = 0.8 and k = 4, how many tokens per step do you expect?
3. What exact rule keeps the output distribution unchanged when sampling?
4. Why might a 0.5B draft make a 1.5B target *slower*?
5. What is the main change from EAGLE-2 to EAGLE-3?
6. Why does speculative decoding help less at batch 64 than at batch 1?

<details>
<summary>Answers</summary>

1. Decode is memory bound: the weights are read once per pass whatever the number of positions, and
   the extra FLOPs fit in idle compute.
2. (1 - 0.8^5) / 0.2 = (1 - 0.328) / 0.2 = **3.36 tokens**.
3. Accept draft x with probability min(1, p(x)/q(x)); on rejection, sample from
   norm(max(0, p - q)). Greedy: accept iff x equals argmax p.
4. The draft costs ~30-50% of a target step (c = 0.32-0.5). With k = 4 and alpha = 0.7 the cost
   (1 + 4c) exceeds the expected 2.77 tokens when c = 0.5 (speedup 0.92x).
5. EAGLE-3 drops feature prediction and predicts tokens directly from fused low, middle and high
   layer features, trained with "training-time test" so it sees its own drafts; this lets it scale
   with more training data (~1.4x over EAGLE-2 per the paper).
6. At large batch the GPU is compute bound, so the k extra positions per sequence cost real time;
   EAGLE-3 reports only 1.38x throughput at batch 64 in SGLang, and vLLM advises measuring per QPS.

</details>

## 12. Sources

All checked 2026-11-25 unless marked.
- Leviathan, Kalman, Matias, Fast Inference from Transformers via Speculative Decoding: https://arxiv.org/abs/2211.17192
- Chen et al., Accelerating LLM Decoding with Speculative Sampling: https://arxiv.org/abs/2302.01318 (not re-fetched; numbers from memory, unverified)
- Stern et al., Blockwise Parallel Decoding: https://arxiv.org/abs/1811.03115 (not re-fetched)
- SpecInfer: https://arxiv.org/abs/2305.09781 (not re-fetched)
- Prompt Lookup Decoding: https://github.com/apoorvumang/prompt-lookup-decoding (not re-fetched)
- Lookahead Decoding: https://arxiv.org/abs/2402.02057 (not re-fetched)
- Medusa: https://arxiv.org/abs/2401.10774
- EAGLE: https://arxiv.org/abs/2401.15077
- EAGLE-2: https://arxiv.org/abs/2406.16858
- EAGLE-3: https://arxiv.org/abs/2503.01840
- DeepSeek-V3 Technical Report (MTP results): https://arxiv.org/abs/2412.19437
- SuffixDecoding: https://arxiv.org/abs/2411.04975 (not re-fetched)
- vLLM speculative decoding docs: https://docs.vllm.ai/en/latest/features/speculative_decoding/
- SGLang speculative decoding docs: https://docs.sglang.io/advanced_features/speculative_decoding.html
- TensorRT-LLM speculative decoding docs: https://nvidia.github.io/TensorRT-LLM/latest/features/speculative-decoding.html
- llama.cpp speculative docs: https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md
- LMDeploy speculative decoding docs: https://lmdeploy.readthedocs.io/en/latest/advance/spec_decoding.html
- LMSYS blog, MTP in SGLang: https://www.lmsys.org/blog/2025-07-17-mtp
- AMD ROCm blog, MTP on MI300X: https://rocm.blogs.amd.com/software-tools-optimization/mtp/README.html
- HF Transformers generation strategies (assisted generation, prompt lookup): https://huggingface.co/docs/transformers/generation_strategies (not re-fetched)
- ULIE: [decisions.md](../../../decisions.md) D10, D14, D17, D18, D20; [architecture.md](../../../design-history/architecture.md); [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md); [ADR-0017](../../../adr/0017-token-budget-step-scheduler.md); [ADR-0019](../../../adr/0019-observability-metrics-and-profiling-markers.md); [ADR-0021](../../../adr/0021-testing-and-benchmarking-approach.md)
