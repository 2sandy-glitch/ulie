# tests/golden/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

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
