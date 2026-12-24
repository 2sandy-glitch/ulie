# Module: sampler

**Owner:** Santhosh · **Status:** in progress (T16 CPU sampler built) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/sampler/` (host side); device kernels in `src/backends/cuda/kernels/`. Part of
[architecture v2](../README.md).

## Purpose

Pick the next token for each request from the model's scores (logits), on the device, in a way
that is reproducible regardless of batch order.

## Responsibilities

| Area | What it does |
|---|---|
| Parameters | Per request: temperature, top-k, top-p, seed, stop ids, `max_tokens`; validated by the server |
| Greedy | Arg-max; ties broken by the lowest token id |
| Random sampling | temperature, then top-k, then top-p, then a draw |
| RNG | Philox keyed by `(seed xor request_id, position)`: stateless, so results do not depend on batch order or step count (D29) |
| Output | Writes the token id into the request's state row on the device and into a small buffer copied to the host |
| Params on device | Sampling params live in the state row; no per-step host upload unless they change |

## Interface sketch

```cpp
struct SamplingParams {
  float temperature = 1.0f; int top_k = 0; float top_p = 1.0f;
  std::optional<uint64_t> seed; int max_tokens; std::vector<int32_t> stop_ids;
};

Status validate(const SamplingParams&, int vocab_size);   // server calls this; 4xx on error

// Device op, registered in the ops registry as OpKind::Sample
void launch_sample(const TensorView logits, const StateRows& rows,
                   const DeviceSpan<int32_t>& idx_mapping, DeviceSpan<int32_t> out_ids,
                   Stream&);
```

## Depends on

[core](core.md), [kernels](kernels.md), [ops-registry](ops-registry.md). Used by
[engine-loop](engine-loop.md).

## Build days

| Day | Date | Work |
|---|---|---|
| 6-7 | 2026-12-05 to 2026-12-06 | Params, greedy and random sampling on CPU, Philox |
| 13 | 2026-12-12 | GPU sampler kernel (with the kernels work) |

## Tests

- Greedy equals arg-max on random logits; ties pick the lowest id.
- Philox: published test vectors; same key and counter give the same draw on CPU and GPU.
- Distribution test (chi-square) on a fixed small vocabulary for temperature, top-k, top-p.
- Same seed, different batch positions: same tokens.

## Not in v0.1.0

Repetition and frequency penalties (v0.2), sort-free top-p on GPU,
grammar masks.

## As built (T16, 2026-12-01, branch feat/T16-sampler)

Module `ulie::sampler`, namespace `ulie::sampler`, headers included as `sampler/<name>.h`. CPU
only; the GPU kernel (T24) must follow the same order and the same draw rule. Depends on core
only, so the engine loop (T15) and the server (T17) can call it directly.

| File | Job |
|---|---|
| `philox.h/.cpp` | `philox4x32_10` (own code, from the Salmon et al. paper); `DrawKey{seed, stream, position}`; `uniform_double` |
| `sampling_params.h/.cpp` | `SamplingParams`, `validate(params, vocab_size)`, `is_greedy`, `resolve_seed` |
| `logit_filters.h/.cpp` | `Candidate`, `ranks_before`, `apply_temperature`, `apply_top_k`, `apply_top_p`, `apply_min_p`, `draw_index` |
| `sampler.h/.cpp` | `Sampler::sample(logits, params, key, allowed_mask)`: the whole chain for one sequence |
| `stop_checker.h/.cpp` | `StopChecker` (stop ids, EOS, `max_tokens`, stop strings with hold-back), `FinishReason` |

Single-sequence use: `engine::sample_generate` (`src/engine/generate/sample_generate.h`) runs prefill plus
decode with the sampler and a `StopChecker`; `ulie generate` uses it. `greedy_generate` (T11) is
unchanged and still serves the golden tests.

### Random stream (D29)

| Philox input | Value |
|---|---|
| Key (2 x 32 bit) | the 64-bit seed, low word first |
| Counter (4 x 32 bit) | position low, position high, stream low, stream high |
| Draw | `((word0 << 32 \| word1) >> 11) * 2^-53`, a double in [0, 1) |

- `stream` is 0. Choice `c` of a request with `n` > 1 uses seed + `c` (ST3,
  [RFC-0005](../../rfcs/0005-choices-as-sequences.md)), so a single request can repeat it. It is **not** the server's request id: the interface sketch above said `seed xor request_id`,
  but that would make the same seed give different text in two requests, against FR-D04. The
  request id stays out.
- `position` is the sequence position of the token being sampled (prompt length + step).
- No seed: `resolve_seed` draws one from `std::random_device`; `ulie generate` prints it in the
  summary so the run can be repeated.
- Checked against the three Random123 `philox4x32 10` known-answer vectors.

### Order and rules (FR-D02, FR-D03)

1. Every logit must be finite: NaN or Inf fails this request only (`kInvalidArgument`, naming
   the token id and position).
2. Allowed-token mask (FR-D12 seam; empty = all) and `logit_bias` (OpenAI, [-100, 100]).
3. Penalties: placeholder, v0.2 (FR-D09).
4. Greedy when `temperature` < 1e-5 (so 0 is greedy): arg-max, ties to the lowest id, the same as
   the T11 `argmax_ref`.
5. Else temperature (logit / T in FP32), top-k (exactly k by rank, ties at the boundary to the
   lower id, `nth_element`), top-p (sort by rank, smallest prefix whose probability reaches
   `top_p`, at least one), min-p (`logit >= max + log(min_p)`), then the draw.
6. Each step returns the survivors in ascending id order. The draw is an inverse CDF over them in
   that order, softmax in double with the max subtracted; rounding at the end falls back to the
   last candidate with a non-zero weight.

Differences from Hugging Face to know: HF top-k keeps every token tied with the k-th (ours keeps
exactly k); probabilities are in double here. Greedy and filtered sets match on untied logits.

Validation limits: temperature [0, 2], `top_k` >= 0, `top_p` (0, 1], `min_p` [0, 1],
`max_tokens` >= 1, stop token ids and bias ids < vocab, at most 16 stop strings of 1-256 bytes.

### Stop rules (FR-D06, FR-D07)

- Token-id rules first, before detokenizing: an EOS id (all of the model's, unless `ignore_eos`)
  or a stop token id ends with `stop`; its text is not output. The `max_tokens`-th token ends with
  `length`; its text is output.
- Stop strings are matched on decoded text. The match that **ends** first wins (ties: the one that
  starts first), so the result is the same however the text was split into tokens; a test checks
  2,000 random splits against the one-piece result. The text before the match is output; the stop
  string is not (OpenAI behaviour).
- Hold-back: the last (longest stop string - 1) **bytes** are held, moved back to a UTF-8
  character start, so a partial stop string is never sent and a character is never split. Bytes
  hold at least as much as characters would.
- At the end the caller passes the decoder's held tail through `add_text` and sends `finish()`.
- Not built yet: `min_tokens` (FR-D08 Should), the context-length stop (the engine loop's job).

### Costs (CPU)

One pass to check finiteness, one copy of the logits for the bias, a candidate list of the vocab
size, and a full sort only when `top_p` < 1. Correctness first; the GPU sampler (T24) and a
sort-free top-p are later work. Not measured yet.

## GPU sampler (T24)

`gpu::sample` in `src/backends/cuda/kernels/sampler.cu`, one block of 512 threads per row, CUDA and
HIP from one source. It runs the chain of `Sampler::sample` step for step: finite check, mask and
logit bias, then greedy arg-max (ties to the lowest id) or temperature, top-k, top-p, min-p and the
inverse-CDF draw. The uniform number comes from the host (`uniform_double(key)` in `SampleRow.u`),
so the random stream is the CPU's own Philox stream (D29).

| Step | How the GPU does it | Same as the CPU because |
|---|---|---|
| top-k | radix select over order-preserving 32-bit keys of the logits (4 passes of 8 bits); ties at the k-th key kept from the lowest id | the rank order is the CPU's (higher logit, then lower id) |
| top-p | binary search over the keys for the cut with mass(>= key) >= target, sums in a fixed order; ties at the cut kept from the lowest id while the mass before them is under the target | the kept set is the CPU's rank-order prefix |
| min-p | logit >= max + log(min_p) in double | the same comparison |
| draw | per-thread id chunks in ascending order, chunk totals scanned in thread order, the crossing found inside its chunk | the CPU walks the survivors from the lowest id |

Sums of exp() are in double, but in another order than the CPU's, so a draw could differ only when
u * total lands within rounding of a boundary; no row in the test grid does. Errors end the row
with a code: `kSampleNonFinite` (NaN or infinite logit), `kSampleNoneAllowed` (empty mask).
Penalties are not on the GPU yet (they are v0.2 on the CPU too).

Tests (`tests/unit/backend_gpu/gpu_sampler_test.cpp`, RTX A4000): the GPU picks the CPU's token
for every row of 10 settings mixes x 3 logit shapes (normal, heavily tied, one peak) x up to 16
seeds, over vocab 1, 7, 1000, 32000 and 151936; masks and logit bias; bad rows. Two planted bugs
(one extra tie kept in top-k, ties not trimmed in top-p) fail the grid.

## As built (ST4): log-probabilities

`sampler/token_logprobs.h`: `token_logprobs(logits, token, top_n)` gives the sampled token's
log-probability and the `top_n` best tokens (best first, ties to the lower id). Off by default;
`SamplingParams::logprobs` holds the count (0-20) for a request that asks.

| Point | As built |
|---|---|
| Distribution | log-softmax of the raw FP32 logits, before mask, bias, penalties, temperature and filters (FR-D10) |
| Arithmetic | double, largest logit subtracted first; one pass for the sum, one with a sorted list of `top_n` |
| Path | `StepBatch::sample` right after the token is drawn, so the CPU and the GPU runner share it; `StepResult::logprobs` -> `EngineOutput::logprobs` -> `EngineEvent::logprobs` |
| Effect on tokens | none: the draw is done first and reads the same logits |

**Limit against Hugging Face.** No new tolerance and no new golden. The locked FP32 rule lets every
logit be off by d = atol + rtol * max|golden|. logsumexp then moves by at most d (it is monotone,
and adding d to every logit adds d to it), so a log-probability, which is a logit minus that sum,
is off by at most 2 d. The tests use 2 d (`tests/integration/models/logprob_golden.h`): against
log-softmax of the full golden logits where a golden stores them (the first steps), and as
differences to the golden top-1 on every step, where the sum cancels.
Measured worst on the CPU through the engine: 0.071 x the limit (Qwen3-0.6B), 0.011 x (tiny models).

**Cost.** Two passes over the vocabulary per token that asks, on the host. Not measured yet.

**GPU sampler.** The GPU runner still samples on the host over copied logits, so `sampler.cu` has no
log-probability output. That comes with its wiring into the engine (#43).

## Decisions

D29, [ADR-0004](../../adr/0004-kernel-strategy-split-hybrid.md).
