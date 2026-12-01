# src/tokenizer/

**Owner:** Santhosh · **Status:** in progress (T09) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

Text to token ids and back, plus chat templates.

| Item | Plan |
|---|---|
| Goes here | C++ wrapper over the Rust Hugging Face tokenizers C shim, chat template rendering, streaming UTF-8-safe detokenizer |
| Never here | A hand-written BPE (not a goal), Python at run time |
| Key interfaces | `Tokenizer::encode` / `decode`, `StreamingDecoder::push` / `finish`, `ChatTemplate::render` |
| Files | `shim/` (Rust crate, `ulie_tok.h`), `tokenizer.cpp`, `streaming_decoder.cpp`, `chat_template.cpp`, `shim_bridge.*` (status mapping, buffer owners) |
| Depends on | core; Rust shim built by CMake (see [third_party](../../third_party/README.md)) |
| Planned build day | Day 4, 2026-12-03 (T09) |

Design: [tokenizer](../../docs/design/modules/tokenizer.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
