# Module: sampler

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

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

min-p, repetition and frequency penalties, logprobs and n>1 (stretch), sort-free top-p on GPU,
grammar masks.

## Decisions

D29, [ADR-0004](../../adr/0004-kernel-strategy-split-hybrid.md).
