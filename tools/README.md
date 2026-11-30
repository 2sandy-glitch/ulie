# tools/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Developer tools. Never needed at run time; the `ulie` binary has no Python dependency.

| Item | Plan |
|---|---|
| Goes here | Hugging Face golden-file script (token ids, logits, per-layer activations), results-JSON schema checker, compatibility-matrix updater |
| Never here | Anything the engine imports or calls at run time |
| Language | Python for HF-side tools (pinned requirements file); C++ where it ships |
| Planned build day | Day 3, 2026-12-02 (T06) |

Layout: [repository-layout.md](../docs/developer-guide/repository-layout.md)
