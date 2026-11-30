# Adding a model architecture

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

> **Planned.** The registry lands in December (Llama-layout family). This checklist is updated
> when the first architecture is added. Design: [design/modules/models.md](../design/modules/models.md).

## 1. Decide if it is a new architecture

| Case | What to do |
|---|---|
| Same layout as Qwen3 / Qwen2.5 / Llama 3, different sizes | Nothing: the config normaliser handles it. Add a golden test |
| Small difference (bias on QKV, Q/K norm, tied embeddings, different RoPE scaling) | Add a flag to the normalised config and handle it in the shared Llama-layout forward |
| New block type (MoE, sliding window, state-space layer) | Open an RFC first (D35) |

## 2. Steps

1. **Open a "model request" issue** with the Hugging Face repo id and revision.
2. **Make the golden first** (separate PR): run `tools/` script with Hugging Face `transformers`
   in FP32 to write the prompt set, greedy tokens, per-layer activation summaries and near-tie
   steps into `tests/golden/<model>/`. Santhosh approves this PR.
3. **Config:** map the model's `config.json` fields to the normalised config in `src/models/`.
   Unknown fields that change the math are errors, not warnings.
4. **Weights:** list the tensor name mapping. The loader checks every tensor exists with the right
   shape and dtype; extra or missing tensors fail the load.
5. **Registry:** register the architecture name(s) from `config.json` `architectures`.
6. **Tokenizer and chat template:** confirm token ids match Hugging Face on the tokenizer test
   corpus, and the chat template renders identically.
7. **Run:** CPU FP32 golden must match exactly. Then GPU goldens on any GPU available.
8. **Docs:** add a row to [user-guide/models.md](../user-guide/models.md) and the
   [changelog](../../CHANGELOG.md) "Unreleased" section.

## 3. Done-checks

| Check | Pass rule |
|---|---|
| Config + weights load | Strict load passes; a corrupted shard fails with a clear message |
| Tokenizer | Ids identical to Hugging Face on the corpus |
| CPU FP32 golden | Exact greedy match; per-layer diffs within the locked tolerance |
| GPU golden | 100% greedy match except recorded near-ties |
| Invariance | Same output at batch 1 and in a mixed batch |
