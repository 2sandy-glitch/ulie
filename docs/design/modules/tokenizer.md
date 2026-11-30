# Module: tokenizer

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/tokenizer/` (C++ wrapper and the Rust shim crate). Part of [architecture v2](../README.md).

## Purpose

Turn text into token ids and back exactly as the model was trained, and render the model's chat
template. One wrong id is a silent error, so ULIE reuses the reference tokenizer.

## Responsibilities

| Area | What it does |
|---|---|
| Rust C shim | A small Rust crate over Hugging Face `tokenizers` (pinned), exporting `extern "C"` functions `ulie_tok_*`. `Cargo.lock` is committed |
| `Tokenizer` | encode, vocab size, special tokens, from `tokenizer.json` |
| Streaming decode | `DecodeStream` from the shim turns ids into text pieces and handles split UTF-8 |
| Chat template | Render the model's Jinja template (a C++ Jinja subset) with step, size and time caps; request-supplied templates off |
| Stop handling help | Hold back text that might be the start of a stop string |

## Interface sketch

```cpp
class Tokenizer {
 public:
  static Result<std::unique_ptr<Tokenizer>> from_file(const fs::path& tokenizer_json);
  virtual std::vector<int32_t> encode(std::string_view text, bool add_special) const = 0;
  virtual std::unique_ptr<DecodeStream> decode_stream(bool skip_special) const = 0;
  virtual int32_t vocab_size() const = 0;
};

class DecodeStream { public: virtual std::string step(int32_t id) = 0; };

class ChatTemplate {
 public:
  static Result<ChatTemplate> from_config(const fs::path& tokenizer_config);
  Result<std::string> render(const std::vector<Message>&, bool add_generation_prompt) const;
};
```

C shim rules: plain C types only, caller frees with the matching `ulie_tok_free_*`, no Rust panic
crosses the border (each function catches and returns an error code).

## Depends on

[core](core.md); Rust toolchain at build time only. Used by [server-api](server-api.md) and the
`ulie generate` command.

## Build days

| Day | Date | Work |
|---|---|---|
| 2-3 | 2026-12-01 to 2026-12-02 | Shim crate, CMake + Cargo build on Linux, Windows, macOS |
| 4-5 | 2026-12-03 to 2026-12-04 | Chat template, streaming decode, golden tests |

## Tests

- Golden: ids for a fixed text corpus (ASCII, emoji, CJK, Tamil, code) equal Hugging Face's.
- Template output equals `apply_chat_template` from Hugging Face for fixed message lists.
- Streaming decode joined equals full decode for every corpus line.
- Template caps: a template that loops forever is stopped with an error.

## Not in v0.1.0

Own BPE (an optional learning item), tool-call and reasoning parsers.

## Decisions

D11, [ADR-0006](../../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md),
[ADR-0020](../../adr/0020-security-model.md).
