# Structured / constrained decoding

| Field | Value |
|---|---|
| Topic | Structured (constrained, guided) decoding: grammars, JSON Schema, XGrammar, llguidance, Outlines; overhead; fit with batching |
| Date | 2026-11-26 |
| ULIE status | After v1.0 (Phase 5, epic E6.4). PRD rows FR-A27 (structured outputs) and FR-A28 (tools). The v1 seam is a `GrammarBackend` interface plus a logits-mask hook in the sampler |
| Related notes | [api-and-serving](../../domains/api-and-serving.md) F6, [recommended-stack](../../recommended-stack.md) §1, [speculative-decoding](speculative-decoding.md), [continuous-batching](continuous-batching.md) |

## 1. Plain-English summary

- **The problem:** a model asked for JSON usually gives JSON, but not always. A missing brace or a
  wrong field name breaks the program that reads it.
- **The fix:** at every decode step, work out which tokens could still lead to valid output. Set the
  score of every other token to minus infinity. Then sample as usual.
- **The rule comes from a grammar.** A JSON Schema, a regex or an EBNF grammar is compiled into an
  automaton. The automaton says which bytes may come next. The engine turns that into a **token
  mask** (one bit per vocabulary entry).
- **The hard part is speed.** The vocabulary has 128k-152k tokens. Checking each one against the
  grammar every step, for every sequence in the batch, is too slow if done naively.
- **Modern libraries make it nearly free.** XGrammar precomputes most of the mask per grammar state
  and checks under 1% of tokens at run time (under 40 µs per token for JSON). llguidance walks a
  token trie with a fast lexer (~50 µs per token for a 128k vocabulary). Both run on the CPU while
  the GPU runs the forward pass.
- **It guarantees syntax, not truth.** The JSON parses and has the right keys. The values can still
  be wrong.
- **It is the default in big engines.** vLLM, SGLang and TensorRT-LLM use XGrammar by default and
  offer llguidance. llama.cpp has its own GBNF grammars and an llguidance option.
- **For ULIE:** after v1.0. A `GrammarBackend` interface, XGrammar first, llguidance second. Masks
  are computed on the CPU and overlapped with the GPU step.

**Everyday analogy.** A form with a strict shape: "date: __/__/____". A person filling it in still
chooses the digits, but the form will not let them write letters in a digit box. The model is the
person. The grammar is the form. The token mask is the box that refuses wrong characters. The form
makes the shape right. It does not make the date right.

## 2. The problem it solves

How often do models fail without constraints? Sourced numbers:

| Measurement | Without constraint | With constraint | Source |
|---|---|---|---|
| OpenAI "complex JSON schema following" eval, gpt-4-0613 (prompting only) | under 40% | n/a | [OpenAI, Aug 2024](https://openai.com/index/introducing-structured-outputs-in-the-api/) (checked 2026-11-26) |
| Same eval, gpt-4o-2024-08-06 trained for schemas | 93% | 100% | same |
| Function calling, syntactic correctness (XGrammar paper, Table 4) | 62% | 100% | [XGrammar paper](https://arxiv.org/html/2411.15100v3) (checked 2026-11-26) |
| XML code generation, syntactic correctness | 80% | 100% | same |
| JSONSchemaBench "GitHub Hard", Llama-3.2-1B, schema compliance | 0.13 | 0.41-0.69 (open engines) | [JSONSchemaBench](https://arxiv.org/html/2501.10868v3) Table 4 (checked 2026-11-26) |

The gap is worst for small models. ULIE's reference models (Qwen3-0.6B, Qwen2.5-1.5B-Instruct) are
small, so they need the constraint most.

What it costs, per decode step and per constrained sequence:

| Cost | Size for Qwen2.5-1.5B-Instruct (vocab 151,936) | Notes |
|---|---|---|
| Token bitmask | 151,936 / 32 = 4,748 int32 words = **~19 KB** | Copied host to GPU each step |
| Mask for batch 32 | ~608 KB | ~40-50 µs over PCIe 3 x16 (T4); estimate |
| Applying the mask on GPU | Read and write 32 x 151,936 FP32 logits = ~39 MB | ~0.12 ms at 320 GB/s (T4); estimate |
| CPU mask compute | <40 µs (XGrammar, JSON) to ~50 µs (llguidance, 128k vocab) per sequence | Single core; sources in §7 |
| Grammar compile | 0 s (llguidance) to seconds (Outlines, some XGrammar schemas) | Once per new schema; cache it |

Vocabulary size from [Qwen2.5-1.5B-Instruct config.json](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json)
(checked 2026-11-26). The T4 decode floor for this model is ~9.7 ms per step (see
[speculative-decoding](speculative-decoding.md) §2). So a 1-2 ms CPU mask for the whole batch fits
inside one GPU step, if it runs in parallel.

## 3. How it works, step by step

### 3.1 The core maths

At step t the model gives logits z over the vocabulary V. The grammar state s_t gives a mask
m(s_t) in {0,1}^|V|. The constrained distribution is:

```
z'_i = z_i            if m_i = 1
z'_i = -infinity      if m_i = 0

p'(i) = softmax(z')_i = p(i) * m_i / sum_j ( p(j) * m_j )
```

So the allowed tokens keep their relative odds. The probability of the banned tokens is spread over
the allowed ones in proportion. Temperature, top-k, top-p and min-p are applied **after** the mask
(otherwise top-k could pick only banned tokens and leave nothing).

After a token is chosen, the grammar consumes its bytes: s_{t+1} = advance(s_t, bytes(token)).
End of sequence (EOS) is allowed only when the grammar is in an accepting state.

Note: p' is a **local** fix. It is not the same as "the model's distribution, given that the whole
output is valid". The difference can bias outputs
([Grammar-Aligned Decoding, Park et al.](https://arxiv.org/abs/2405.21047), NeurIPS 2024, checked
2026-11-26). Engines accept this bias in exchange for speed.

### 3.2 From schema to automaton

```
JSON Schema / regex / EBNF
        |  compile (once per schema, cached)
        v
grammar (rules)  -->  automaton
                        - regex: finite-state machine (FSM)
                        - JSON with nesting / CFG: pushdown automaton (PDA = FSM + stack)
        |  per-token-vocabulary preprocessing (XGrammar) or lazy (llguidance)
        v
per step: state -> token bitmask -> GPU logits masking -> sample -> advance state
```

- **Regex → FSM** (Outlines). Each FSM state gets a precomputed list of allowed tokens. A step is a
  lookup ([Willard and Louf 2023](https://arxiv.org/abs/2307.09702), checked 2026-11-26). Cheap
  per step but costly to build, and an FSM cannot express unbounded nesting.
- **CFG → PDA** (XGrammar, llama.cpp GBNF). Each rule is a small automaton. Calling a rule pushes a
  return point on a stack. An ambiguous grammar may keep several stacks alive at once
  ([XGrammar paper](https://arxiv.org/html/2411.15100v3) §PDA, checked 2026-11-26).
- **Lexer + Earley parser** (llguidance). A regex lexer (built on regex derivatives) turns bytes
  into lexemes. An Earley parser handles the grammar over lexemes. The token mask is found by
  walking a trie of all token strings
  ([llguidance README](https://github.com/guidance-ai/llguidance), checked 2026-11-26).

### 3.3 Why naive masking is slow, and the two fixes

Naive: for each of 151,936 tokens, feed its bytes to a copy of the automaton and see if it survives.
That is ~150k automaton runs per sequence per step. The XGrammar ablation shows a plain PDA takes
**65.8 ms per token** on Llama-3.1-8B (128k vocab), far above a 5-10 ms GPU step.

| Fix | Idea | Result in its paper / README |
|---|---|---|
| XGrammar: adaptive token mask cache | For each automaton node, split the vocab into **context-independent** tokens (valid or invalid whatever the stack holds; precomputed) and **context-dependent** ones (checked at run time). Under 1% are context-dependent (1,134 of 128k for JSON; 120 after "context expansion"). Store each node's set in the smallest of three formats | 65.8 ms → 0.018 ms per token after all steps; cache 160 MB → 0.46 MB |
| llguidance: trie walk + lexer | Walk the token trie once, pruning a whole subtree when its prefix is invalid. The lexer handles most bytes; the parser runs on under 0.5% of tokens | ~50 µs per token for 128k vocab; no meaningful startup cost |

Sources: [XGrammar paper](https://arxiv.org/html/2411.15100v3) ablation table;
[llguidance README](https://github.com/guidance-ai/llguidance); [llama.cpp llguidance doc](https://github.com/ggml-org/llama.cpp/blob/master/docs/llguidance.md)
(all checked 2026-11-26).

### 3.4 Worked example: Qwen2.5-1.5B-Instruct, one JSON field

Request (OpenAI style):

```json
{"response_format": {"type": "json_schema", "json_schema": {"name": "a", "strict": true,
  "schema": {"type": "object", "properties": {"answer": {"type": "integer"}},
             "required": ["answer"], "additionalProperties": false}}}}
```

The schema compiles to roughly this grammar (whitespace rules left out):

```
root    ::= "{" ws "\"answer\"" ws ":" ws integer ws "}"
integer ::= "-"? ("0" | [1-9] [0-9]*)
```

Step by step (token strings are illustrative; the real split depends on Qwen's BPE merges):

| Step | Text so far | Allowed next (examples) | Banned (examples) | Note |
|---|---|---|---|---|
| 1 | (empty) | `{`, `{"`, `{"answer` if such tokens exist | `Sure`, ` Here`, `` ``` `` | Kills the "Sure! Here is the JSON" preamble |
| 2 | `{"` | `answer`, `ans`, `a` | `name`, `result` | Only prefixes of the one allowed key |
| 3 | `{"answer"` | `:`, `":`, ` :` | `,`, `}` | Required key must be followed by a colon |
| 4 | `{"answer":` | ` `, `4`, `42`, `-`, ` 7` | `"`, `true`, `null` | Integer only. Many digit tokens allowed: a large mask |
| 5 | `{"answer": 42` | `0`-`9` tokens, `}`, ` }` | `.`, `,` | `.` banned: integer, not number |
| 6 | `{"answer": 42}` | EOS (`<|im_end|>`) only | everything else | Accepting state: EOS allowed |

At step 4, say the raw model probabilities among allowed tokens are `42`: 0.30, `4`: 0.05,
` 42`: 0.05, all other allowed: 0.02. Banned tokens (`"` and text) hold the remaining 0.58. After the
mask, the allowed mass is 0.42, so p'(`42`) = 0.30 / 0.42 = **0.71**, p'(`4`) = 0.12, p'(` 42`) = 0.12.
Greedy picks `42` in both cases; sampling now never picks a quote.

Cost on a T4 for this request at batch 32: mask compute 32 x ~40 µs = ~1.3 ms on one core (or
~0.2 ms on 6 cores), mask copy ~50 µs, mask apply ~0.12 ms. The forward pass takes ~10+ ms. If the
CPU work overlaps the forward pass, the visible cost is just the ~0.17 ms of copy and apply: under
2%. If it runs serially, it adds ~1.5 ms: ~15%. **Overlap is the whole game.**

### 3.5 Jump-forward (fast-forward) tokens

At step 2 and 3 above, the grammar allows only one continuation (`answer":`). The engine can
append those tokens directly and prefill them in one pass, instead of decoding them one at a time.
SGLang called this "compressed FSM" / jump-forward and reported up to 2x lower latency and 2.5x
throughput on llama-7B, A10 ([LMSYS blog, Feb 2024](https://lmsys.org/blog/2024-02-05-compressed-fsm/),
checked 2026-11-26). llguidance calls them "fast-forward tokens". The catch is tokenization: forced
text must be retokenized the way the model would have split it, which cost ~4% in SGLang's case.

## 4. Key papers and history

| Year | Work | What it added |
|---|---|---|
| 2023-03 | llama.cpp GBNF grammars | CFG constraints in a local engine; grammar given as text |
| 2023-07 | [Willard and Louf, "Efficient Guided Generation"](https://arxiv.org/abs/2307.09702) (Outlines) | Regex → FSM with a vocabulary index per state |
| 2023 | Microsoft Guidance | Interleaved templates and constraints; later split out llguidance |
| 2024-02 | [SGLang compressed FSM](https://lmsys.org/blog/2024-02-05-compressed-fsm/) | Jump-forward decoding, retokenization fix |
| 2024-05 | [Grammar-Aligned Decoding](https://arxiv.org/abs/2405.21047) | Showed constrained decoding distorts the distribution; proposed a fix |
| 2024-08 | [OpenAI Structured Outputs](https://openai.com/index/introducing-structured-outputs-in-the-api/) | Made `json_schema` + `strict` the API standard; CFG-based; schema cached |
| 2024-08 | ["Let Me Speak Freely?"](https://arxiv.org/abs/2408.02442) | Claimed format limits hurt reasoning. Rebutted by [dottxt "Say What You Mean"](https://blog.dottxt.ai/say-what-you-mean.html) (structured slightly better when prompts are fair) |
| 2024-11 | [XGrammar](https://arxiv.org/abs/2411.15100) (MLSys 2025) | Context-independent token cache, persistent stack, GPU overlap; up to 100x faster |
| 2025-01 | [JSONSchemaBench](https://arxiv.org/abs/2501.10868) | 10k real schemas; compares coverage, speed and quality of six engines |
| 2025-06 | llguidance v1.0.0 | Earley + derivative lexer; used by OpenAI for JSON Schema |
| 2026-01/05 | [XGrammar-2](https://arxiv.org/abs/2601.04426) / [MLC blog](https://blog.mlc.ai/2026/05/04/xgrammar-2-fast-customizable-structured-generation) | TagDispatch (switch grammar on a trigger tag), cross-grammar cache; "structural tag" format for tool calls and reasoning channels |

All links checked 2026-11-26. llama.cpp GBNF date and Guidance date are from memory, unverified.

## 5. How engines implement it

| Engine | Libraries | Default | Request surface | Mask timing | Source pointers |
|---|---|---|---|---|---|
| vLLM | XGrammar, llguidance (`guidance`), Outlines; lm-format-enforcer removed in v0.35.0 | `auto` (picks per request) | `response_format` `json_schema`; `structured_outputs` {`choice`, `regex`, `json`, `grammar`, `structural_tag`}; old `guided_*` removed v0.12.0 | Scheduler-side `StructuredOutputManager` fills bitmasks (parallel above 128 requests, per v0.14 docs); worker copies the bitmask async and masks logits with a kernel | `vllm/v1/structured_output/`, `vllm/v1/worker/gpu/structured_outputs.py` ([API docs](https://docs.vllm.ai/en/v0.15.1/api/vllm/v1/worker/gpu/structured_outputs/)) |
| SGLang | XGrammar, Outlines (JSON + regex only), llguidance | XGrammar | `json_schema`, `regex`, `ebnf`, `structural_tag`; one constraint per request | Overlap with GPU per XGrammar co-design; jump-forward from the compressed-FSM work | `python/sglang/srt/constrained/` (path from memory, unverified) |
| TensorRT-LLM | XGrammar, llguidance | Chosen at `LLM(...)` via `guided_decoding_backend` | `GuidedDecodingParams` (`json`, `regex`, `ebnf`, `structural_tag`); `response_format` in `trtllm-serve` | Structural tag only with XGrammar | [Guided decoding docs](https://nvidia.github.io/TensorRT-LLM/latest/features/guided-decoding.html) |
| llama.cpp | Own GBNF (PDA over code points); llguidance with `-DLLAMA_LLGUIDANCE=ON` (needs Rust) | GBNF | `grammar`, `json_schema`, `response_format`; `--grammar`, `--json` | CPU, inside the sampler chain; same thread as the step | `src/llama-grammar.cpp`, `common/json-schema-to-grammar.cpp`, [grammars/README](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md), [llguidance.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/llguidance.md) |
| LMDeploy | Library not named in docs | n/a | `response_format` `json_schema` (only type documented); PyTorch and TurboMind backends | Not documented | [Structured output docs](https://lmdeploy.readthedocs.io/en/latest/advance/structed_output.html) |

Sources: [vLLM structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/),
[SGLang structured outputs](https://docs.sglang.io/advanced_features/structured_outputs.html),
TRT-LLM and LMDeploy links above (all checked 2026-11-26).

Differences that matter to a builder:
- **JSON Schema defaults differ.** llama.cpp GBNF: `additionalProperties` defaults to false and
  unsupported keywords are **skipped silently**. llama.cpp + llguidance: `additionalProperties`
  defaults to true and unsupported schemas are an **error**. OpenAI `strict` mode: a fixed subset.
- **Regex dialect differs.** vLLM backends use Rust-style regex, not Python `re`.
- **Reasoning models.** vLLM applies the grammar after the reasoning section when a reasoning parser
  is set. Grammars with `</think>` need token-level tags, not text literals (vLLM docs above).
- **llama.cpp shortcut (from memory, unverified):** its common sampler first samples without the
  grammar, checks that one token, and only masks the full vocabulary when the check fails. This saves
  work when the model already follows the format.

## 6. Requirements

| Need | Detail | ULIE impact |
|---|---|---|
| Byte-level vocabulary | The library must know each token's exact bytes (byte-level BPE, sentencepiece `▁`, byte-fallback `<0xAB>`) | Export from the `Tokenizer` interface ([ADR-0006](../../../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md)); XGrammar and llguidance build a tokenizer info object from `tokenizer.json` |
| Vocab size padding | Model `vocab_size` (151,936) is larger than tokenizer size; padding ids must be masked off | Mask width = logits width, not tokenizer size |
| CPU cores | ~40-50 µs per sequence per step. Batch 64 = 2.5-3.2 ms single-core | 6-core laptop is enough; use a small thread pool |
| Overlap | Mask for step t+1 cannot start until token t is known. So overlap is with the **forward pass of step t+1**, not across steps | Needs the sampler to wait on the mask; see §9 |
| Pinned host memory | Async H2D copy of the bitmask | Same pinned pool as token ids |
| GPU kernel | Masked fill on logits: trivial, memory-bound | Own kernel with a CPU twin ([D10](../../../decisions.md)) |
| Build | XGrammar: C++ + CMake, Apache-2.0. llguidance: Rust, MIT, Rust ≥1.87 | Rust is already in the toolchain for the tokenizer shim ([recommended-stack](../../recommended-stack.md) "Rust toolchain" row) |
| Licence | Both permissive | Fits [ADR-0022](../../../adr/0022-licence-and-dependency-licence-policy.md) |
| GPU vendor | None. Pure CPU logic plus one simple kernel | Works the same on T4, MI300X and CPU backend |

## 7. Measured gains (sourced) and when it does NOT help

**Overhead numbers.**

| Setting | Result | Source |
|---|---|---|
| XGrammar mask time, Llama-3.1 (128k vocab), Ryzen 9 7950X | <40 µs per token (JSON Schema, CFG JSON); <200 µs (XML, Python DSL) | [XGrammar §4.1](https://arxiv.org/html/2411.15100v3) |
| MLC-LLM TPOT with vs without XGrammar, JSON Schema | batch 1: 6.2 → 6.3 ms; batch 16: 9.0 → 9.2 ms | XGrammar Table 2 |
| SGLang TPOT, Llama-3.1-8B, JSON Schema, H100 | 44.2 ms (old backend) → 6.8 ms (XGrammar); column labels partly inferred | XGrammar Table 1 |
| llguidance mask time, 128k vocab, JSONSchemaBench | avg ~50 µs; p99 0.5 ms; p100 20 ms; <1% of masks over 1 ms | [llguidance README](https://github.com/guidance-ai/llguidance), [llama.cpp llguidance.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/llguidance.md) |
| JSONSchemaBench TPOT, Llama-3.1-8B Q8, A100, llama.cpp backend, GlaiveAI set | LM only 15.40 ms; Guidance 6.37 ms (fast-forward); llama.cpp GBNF 29.98 ms; Outlines 30.33 ms | [JSONSchemaBench Table 2](https://arxiv.org/html/2501.10868v3) |
| Grammar compile time (same table) | Guidance 0.00 s; llama.cpp 0.05 s; Outlines 3.48 s (up to 8.05 s) | same |
| OpenAI first request with a new schema | "under 10 seconds" typical, up to a minute | [OpenAI](https://openai.com/index/introducing-structured-outputs-in-the-api/) |

All checked 2026-11-26. Guidance being **faster** than no constraint comes from fast-forward
tokens (fewer decode steps), not from cheap masking.

**Quality.** JSONSchemaBench (Llama-3.1-8B) found constrained decoding slightly **raised** accuracy:
GSM8K 80.1% (LM only) vs 81.6-83.8% (constrained). dottxt's re-run of the "Let Me Speak Freely"
tasks found structured 0.78 vs 0.77 on GSM8K. The original paper found drops, mostly due to prompts
that differed between the two settings ([dottxt](https://blog.dottxt.ai/say-what-you-mean.html),
checked 2026-11-26).

**When it does NOT help, or hurts:**
- **Free text.** No grammar, no benefit. The only cost is the hook check (must be ~0 when unused).
- **Hard schemas on old engines.** Coverage is far from 100%: on "GitHub Hard", the best open
  engine reached 0.69 compliance, Outlines 0.06 ([JSONSchemaBench](https://arxiv.org/html/2501.10868v3) Table 4).
  Unsupported keywords may be ignored silently (llama.cpp GBNF).
- **New schema every request.** Compile time lands on time-to-first-token. Outlines takes seconds;
  XGrammar-2 claims 6x faster compile than prior engines ([arXiv 2601.04426](https://arxiv.org/abs/2601.04426), checked 2026-11-26).
- **Large batch, many constrained sequences, few CPU cores.** 6 cores x ~10 ms step / 50 µs = ~1,200
  masks per step in theory. Long-tail masks (p100 20 ms) can still stall a whole step.
- **Reasoning models.** Constraining the "thinking" part harms answers. Apply the grammar only after
  the reasoning end tag.
- **Truncation.** If `max_tokens` cuts the output, it is still invalid JSON. The grammar cannot fix a
  too-small budget.
- **Content.** The values can be wrong; the model can also loop forever inside a string or array
  (`"aaaa...`) because the grammar allows it.

## 8. Pitfalls

| Pitfall | What goes wrong | Guard |
|---|---|---|
| Token boundaries | A token like `":` or `"}` spans grammar pieces; a naive checker bans it, so the model is pushed into odd splits and loses quality | Byte-level checking of each token (both libraries do this) |
| Mask after top-k/top-p | top-k picks only banned tokens; nothing left to sample | Apply mask **first**, then temperature and filters |
| EOS handling | EOS allowed too early (invalid JSON) or never allowed (runs to `max_tokens`) | EOS bit = grammar accepting state; also allow the model's stop ids only then |
| Padding vocab | Ids above tokenizer size get sampled after renormalization | Mask them to zero always |
| Stale state with batching | A request preempted and resumed (or a prefix-cache hit) uses the wrong grammar state | Grammar state belongs to the request and is advanced only on committed tokens |
| Speculative decoding | Draft tokens must each be checked against the grammar, and the state rolled back on rejection | Need `rollback(n)` in the backend (XGrammar and llguidance both have it); see [speculative-decoding](speculative-decoding.md) |
| Jump-forward retokenization | Forced text tokenized differently than the model would; later probabilities shift | Retokenize the tail; or skip jump-forward at first |
| Whitespace freedom | Grammar allows unlimited whitespace; model emits newlines forever | Limit whitespace in the compiled grammar (vLLM had a `whitespace_pattern` option) |
| Silent schema subset | Unsupported keywords ignored; client thinks its constraint holds | Reject unsupported schemas with 400, like llguidance |
| Schema not in the prompt | The grammar forces shape, but the model never saw the field meanings | Document it; llama.cpp does not inject the schema into the prompt either |
| Compile cost as DoS | A hostile deep schema takes seconds or minutes to compile | Size limits, compile timeout, cache, count in admission ([ADR-0020](../../../adr/0020-security-model.md)) |
| Logprobs | Should `logprobs` report the masked or raw distribution? Engines differ | Pick one, document it (raw is OpenAI-like; unverified) |

## 9. How ULIE should do it

**Milestone:** after v1.0 (Phase 5, epic **E6.4** in [milestones](../../../design-history/milestones.md)),
PRD **FR-A27** then **FR-A28** ([api.md](../../../prd/api.md)). Order fixed by
[recommended-stack](../../recommended-stack.md) §1: grammar, then tools, then Responses API.
In v1 only the seam exists: an optional per-request mask hook in the sampler, always empty.

```
 HTTP thread                 engine thread (single owner; D17, ADR-0017)          GPU stream
 -----------                 --------------------------------------------         ----------
 parse response_format  -->  admission: GrammarCache.get_or_compile(schema)
 (400 if unsupported)        (compile on a worker; request waits in queue,
                              not in the running batch)
                             schedule() -> StepPlan                         --->  forward(t)
                             while GPU runs forward(t):                           ...
                               thread pool: for each constrained seq i:           ...
                                 matcher_i.fill_mask(bitmask[i])  (CPU)           ...
                               async H2D copy of bitmask (pinned)           --->  mask_logits(t)
                                                                                  sample(t)
                             update(): for each seq: matcher_i.accept(token)
                               if !accepted -> abort request (bug guard)
```

The mask for step t depends on the token from step t-1, which is known before step t is launched.
So it is computed while the GPU runs step t's forward pass, and joined just before the sampler.

Design points, tied to decisions:
- **`GrammarBackend` interface** ([AR-23](../../../prd/architecture.md), [architecture](../../../design-history/architecture.md)
  §"Structured outputs (v1.x)"): `compile(spec) -> GrammarHandle` (cacheable, thread-safe),
  `new_matcher(handle) -> Matcher`, `Matcher::fill_mask(uint32_t* words)`, `accept(token)`,
  `rollback(n)`, `is_terminated()`, `jump_forward() -> string` (later). XGrammar first (C++/CMake,
  in-tree build per [ADR-0018](../../../adr/0018-build-and-dependencies.md)); llguidance second via
  its C API, reusing the Rust toolchain.
- **Tokenizer info** comes from the `Tokenizer` interface ([ADR-0006](../../../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md)):
  per-id bytes, vocab type, special ids, padded `vocab_size`.
- **Sampler** ([architecture](../../../design-history/architecture.md) §4, step 12): `mask_logits` is a new op in
  the ops registry with a CPU twin ([D10](../../../decisions.md), [ADR-0004](../../../adr/0004-kernel-strategy-split-hybrid.md)).
  Order: mask → penalties → temperature → top-k/top-p/min-p → sample. Requests with no grammar
  skip it (bitmask row of all ones, or a per-row flag).
- **Scheduler** ([ADR-0017](../../../adr/0017-token-budget-step-scheduler.md)): grammar state is
  per request and advanced in `update()` only. Preemption keeps the matcher; recompute does not
  touch it. Prefix caching ([ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md)) is
  unaffected: the grammar acts on outputs only.
- **Spec decoding later:** verify drafts one by one with `accept`, `rollback` on rejection, and
  build a mask per draft position (k+1 masks per sequence).
- **API** ([ADR-0011](../../../adr/0011-openai-compatible-http-api.md)): `response_format`
  `json_object` and `json_schema` (`strict`). Unsupported keyword → 400 `invalid_parameter`. No
  silent subset.
- **Limits and security** ([ADR-0020](../../../adr/0020-security-model.md)): max schema bytes,
  max nesting, compile timeout, LRU compile cache; a fuzz target on schema input.
- **Metrics** ([ADR-0019](../../../adr/0019-observability-metrics-and-profiling-markers.md)):
  compile time histogram, cache hit rate, mask time per step (p50/p99), "mask late" count (GPU
  waited on CPU), constrained-request count.
- **Testing** ([ADR-0021](../../../adr/0021-testing-and-benchmarking-approach.md)): all CPU, on the
  laptop. Schema-conformance suite (a slice of JSONSchemaBench), golden outputs on Qwen3-0.6B
  with greedy sampling, and "TPOT with and without grammar" (the FR-A27 check).
- **Benchmark** against vLLM (XGrammar) and llama.cpp (GBNF and llguidance) with the same schemas
  ([D20](../../../decisions.md)).

Open questions (no ADR yet; write one when E6.4 is planned): which backend is default when both are
built; whether to add jump-forward; how to treat `logprobs` under a mask.

## 10. Hands-on exercises

All run on the 6-core laptop. No GPU needed.

1. **Feel the failure rate.** Run Qwen2.5-0.5B-Instruct with llama.cpp on 50 prompts asking for a
   fixed JSON shape. Count how many outputs `json.loads` rejects. Repeat with `--json-schema`.
   Expect a large drop in failures.
2. **Naive mask by hand (Python).** Load Qwen's `tokenizer.json`. Write a checker for the regex
   `-?(0|[1-9][0-9]*)` using Python `re.fullmatch` on prefixes. Time a full-vocab mask in pure
   Python. Expect hundreds of ms: this is the 65.8 ms problem, slower.
3. **Use XGrammar directly.** `pip install xgrammar`. Compile the §3.4 schema for the Qwen2.5
   tokenizer, create a `GrammarMatcher`, fill a bitmask and count allowed tokens at each step. Time
   `fill_next_token_bitmask` over 1,000 calls. Compare with exercise 2.
4. **Same with llguidance.** `pip install llguidance`. Same schema, same counts. Do the allowed
   counts match XGrammar's at every step? Explain any difference (whitespace rules, key order).
5. **Overlap budget.** Using your timings, compute the largest batch a single core can mask inside a
   10 ms step, and inside a 2 ms step (a fast GPU on a tiny model). What changes in the design?
6. **Pitfall hunt.** Apply top-k = 5 **before** the mask on step 4 of §3.4 with a model that prefers
   `"`. Show the empty-candidate bug. Then fix the order.
7. **Write the C++ seam.** Write the `GrammarBackend` header from §9 and a fake backend that
   allows only digits and `}`. Unit-test the sampler order with GoogleTest.

## 11. Quiz

1. What exactly does the mask do to the logits, and how do the remaining probabilities change?
2. Why must temperature, top-k and top-p be applied after the mask?
3. What is a "context-independent" token in XGrammar, and why does it make masking fast?
4. A T4 decode step takes ~10 ms and masking takes 50 µs per sequence on one core. Roughly how many
   constrained sequences can one core handle without slowing the step, and what must be true for that
   to hold?
5. Name two things constrained decoding does **not** guarantee.
6. What extra grammar operation does speculative decoding need, and why?

<details>
<summary>Answers</summary>

1. Banned tokens get logit minus infinity. Allowed tokens keep their relative odds:
   p'(i) = p(i) / (sum of p over allowed tokens). In the §3.4 example, 0.30 / 0.42 = 0.71.
2. Filters keep only the top tokens of the **unmasked** distribution. If all of them are banned,
   nothing valid remains. Masking first makes the filters choose among valid tokens.
3. A token whose validity at an automaton node does not depend on the stack below. Its result is
   precomputed once per grammar. Only the few context-dependent tokens (under 1%, e.g. 120 of 128k
   after context expansion) are checked at run time.
4. About 10 ms / 50 µs = **~200 sequences**. It holds only if the mask is computed **in parallel**
   with the forward pass (overlap), and the long-tail masks (p99 0.5 ms, p100 20 ms) are rare.
5. Any two of: correct values; finishing before `max_tokens` (truncated JSON is still invalid);
   no endless strings or whitespace; an unbiased sample of the model's distribution (grammar-aligned
   decoding); coverage of every JSON Schema keyword.
6. `rollback(n)`: each draft token advances the grammar state; tokens rejected by verification must
   be undone, or the state no longer matches the committed text.

</details>

## 12. Sources

All checked 2026-11-26 unless marked.
- Dong et al., XGrammar (MLSys 2025): https://arxiv.org/abs/2411.15100, full text https://arxiv.org/html/2411.15100v3
- XGrammar repository: https://github.com/mlc-ai/xgrammar
- XGrammar-2 paper: https://arxiv.org/abs/2601.04426 (abstract via search results only)
- XGrammar-2 MLC blog (May 2026): https://blog.mlc.ai/2026/05/04/xgrammar-2-fast-customizable-structured-generation (via search results only)
- llguidance repository: https://github.com/guidance-ai/llguidance
- llama.cpp llguidance doc: https://github.com/ggml-org/llama.cpp/blob/master/docs/llguidance.md
- llama.cpp GBNF README: https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md
- llama.cpp grammar source: https://github.com/ggml-org/llama.cpp/blob/master/src/llama-grammar.cpp
- Willard and Louf, Efficient Guided Generation for LLMs (Outlines): https://arxiv.org/abs/2307.09702
- Geng et al., JSONSchemaBench: https://arxiv.org/abs/2501.10868, full text https://arxiv.org/html/2501.10868v3
- Park et al., Grammar-Aligned Decoding: https://arxiv.org/abs/2405.21047
- Tam et al., Let Me Speak Freely?: https://arxiv.org/abs/2408.02442
- dottxt (Will Kurt), Say What You Mean: https://blog.dottxt.ai/say-what-you-mean.html
- LMSYS, Fast JSON Decoding with Compressed FSM: https://lmsys.org/blog/2024-02-05-compressed-fsm/
- OpenAI, Introducing Structured Outputs in the API: https://openai.com/index/introducing-structured-outputs-in-the-api/
- vLLM structured outputs: https://docs.vllm.ai/en/latest/features/structured_outputs/
- vLLM worker structured outputs API: https://docs.vllm.ai/en/v0.15.1/api/vllm/v1/worker/gpu/structured_outputs/ (via search results)
- SGLang structured outputs: https://docs.sglang.io/advanced_features/structured_outputs.html
- TensorRT-LLM guided decoding: https://nvidia.github.io/TensorRT-LLM/latest/features/guided-decoding.html (via search results)
- LMDeploy structured output: https://lmdeploy.readthedocs.io/en/latest/advance/structed_output.html
- Qwen2.5-1.5B-Instruct config: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json
- ULIE: [decisions.md](../../../decisions.md) D10, D17, D20; [architecture.md](../../../design-history/architecture.md); [prd/api.md](../../../prd/api.md) FR-A27, FR-A28; [prd/architecture.md](../../../prd/architecture.md) AR-23; ADRs [0004](../../../adr/0004-kernel-strategy-split-hybrid.md), [0006](../../../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md), [0011](../../../adr/0011-openai-compatible-http-api.md), [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md), [0017](../../../adr/0017-token-budget-step-scheduler.md), [0018](../../../adr/0018-build-and-dependencies.md), [0019](../../../adr/0019-observability-metrics-and-profiling-markers.md), [0020](../../../adr/0020-security-model.md), [0021](../../../adr/0021-testing-and-benchmarking-approach.md), [0022](../../../adr/0022-licence-and-dependency-licence-policy.md)
