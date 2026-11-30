# src/tokenizer/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Text to token ids and back, plus chat templates.

| Item | Plan |
|---|---|
| Goes here | C++ wrapper over the Rust Hugging Face tokenizers C shim, chat template rendering, streaming UTF-8-safe detokenizer |
| Never here | A hand-written BPE (not a goal), Python at run time |
| Key interfaces | `Tokenizer::encode`, `Tokenizer::decode_stream`, `ChatTemplate::render` |
| Depends on | core; Rust shim built by CMake (see [third_party](../../third_party/README.md)) |
| Planned build day | Day 4, 2026-12-03 (T09) |

Design: [tokenizer](../../docs/design/modules/tokenizer.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
