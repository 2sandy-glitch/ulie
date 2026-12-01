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

Repetition and frequency penalties, logprobs and n>1 (v0.2), sort-free top-p on GPU,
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

Single-sequence use: `engine::sample_generate` (`src/engine/sample_generate.h`) runs prefill plus
decode with the sampler and a `StopChecker`; `ulie generate` uses it. `greedy_generate` (T11) is
unchanged and still serves the golden tests.

### Random stream (D29)

| Philox input | Value |
|---|---|
| Key (2 x 32 bit) | the 64-bit seed, low word first |
| Counter (4 x 32 bit) | position low, position high, stream low, stream high |
| Draw | `((word0 << 32 \| word1) >> 11) * 2^-53`, a double in [0, 1) |

- `stream` is the sequence index inside a request (the choice index for `n` > 1; 0 otherwise).
  It is **not** the server's request id: the interface sketch above said `seed xor request_id`,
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

## Decisions

D29, [ADR-0004](../../adr/0004-kernel-strategy-split-hybrid.md).
