# tests/golden/

**Owner:** Santhosh · **Status:** locked (#4, #44) · **Last updated:** 2026-12-12 · **Applies to:** v0.1.0 (December 2026)

Model output compared with locked Hugging Face reference files.

| Item | Plan |
|---|---|
| Goes here | Golden fixtures (token ids, logits, per-layer activations, recorded near-tie steps), tolerance tables, the tests that read them |
| Never here | Weights (downloaded at test time, never in git); fixtures made by hand |
| Made by | `tools/` golden script (T06) from pinned model revisions |
| Planned build day | Day 3, 2026-12-02 (T06); used from Day 5 (T11) |

**Lock rule (D27).** Golden fixtures and tolerance tables are changed **only by Santhosh**.
An agent or contributor may propose a change in an issue or PR; it never makes one. CODEOWNERS
and a CI check (T05) fail any edit here without the owner's approval.

Gates: CPU FP32 greedy output exactly equals HF, per-layer diffs within the tolerance table;
GPU greedy matches 100% except recorded near-ties. Strategy: [testing.md](../../docs/developer-guide/testing.md) · Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)

## Locked sets (2026-12-12)

| Folder | Model (pinned revision in its manifest.json) |
|---|---|
| `qwen3-0.6b/` | Qwen/Qwen3-0.6B |
| `tiny-qwen3/`, `tiny-qwen2.5/`, `tiny-llama3.2/` | tiny random-weight test models |

`tolerances.json` holds the rules: CPU FP32 ids exact, logits and layer outputs within
`1e-6 + 1e-5 x max|golden|`; GPU FP32 ids exact except recorded near-ties, logits within the same
limit. Every file's SHA-256 is in its folder's `manifest.json` (`make goldens-check`).
