# Module: tokenizer

**Owner:** Santhosh · **Status:** in progress (T09) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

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
| Chat template | Render the model's Jinja template with step, size and time caps; request-supplied templates off. Engine: minijinja in the shim, pending [RFC-0001](../../rfcs/0001-chat-template-engine.md) (the plan was a C++ Jinja subset) |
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

## As built (T09, 2026-12-01)

Branch `feat/T09-tokenizer`. The chat template engine is pending Santhosh's decision on
[RFC-0001](../../rfcs/0001-chat-template-engine.md).

| Part | Where | What it is |
|---|---|---|
| Rust shim | `src/tokenizer/shim/` (`Cargo.toml`, `Cargo.lock`, `src/*.rs`, `ulie_tok.h`) | Static library `ulie_tok_shim`. `tokenizers =0.23.2` with no default features (no onig C library, no esaxx C++, no progress bar, no http); the pure-Rust fancy-regex backend through the `unstable_wasm` switch. `minijinja =3.1.0` and `minijinja-contrib =3.1.0` (pycompat) for templates. No C or C++ code in the crate graph |
| C API | `ulie_tok.h` | `ulie_tok_create_from_file/_bytes`, `_free`, `_encode`, `_min_tokens`, `_decode`, `_token_to_id`, `_id_to_token`, `_vocab_size`, `_special_ids`, `ulie_chat_template_create/_render/_free`, `ulie_tok_last_error` (per thread), `ulie_tok_version`. Status codes, never a panic across the border (`catch_unwind`), every pointer checked, caller frees buffers with `ulie_tok_ids_free` / `ulie_tok_string_free` |
| Build | `cmake/UlieTokShim.cmake` | A custom command runs `cargo build --release --locked --target-dir build/<preset>/cargo`; IMPORTED target `ulie::tok_shim` with the system libraries Rust needs. Configure stops with install steps when cargo is missing. `--offline` only when `CARGO_NET_OFFLINE` is set |
| `Tokenizer` | `include/ulie/tokenizer.h`, `src/tokenizer/tokenizer.cpp` | `open(path)` / `from_json`, `encode(text, add_special)`, `min_tokens(text)`, `decode(ids, skip_special)`, `token_to_id`, `id_to_token`, `vocab_size`, `special_ids`, `is_special`. Ids outside `[0, vocab_size)` are `InvalidArgument` (Hugging Face drops them silently) |
| `StreamingDecoder` | same header, `src/tokenizer/streaming_decoder.cpp` | `push(id)` / `finish()`. Decodes the last released piece plus the held ids and releases text only when it does not end in U+FFFD, the method of Hugging Face's `DecodeStream`. After 16 held ids it releases anyway, so the window stays bounded. An id at or past `vocab_size` adds no text, because models pad their output layer and the sampler may pick such an id (#178); a negative id is `InvalidArgument`. Joined output equals `decode()` |
| `ChatTemplate` | `include/ulie/chat_template.h`, `src/tokenizer/chat_template.cpp`, `shim/src/chat.rs` | `from_model_dir` (`chat_template.jinja` first, then `tokenizer_config.json`, list form uses "default"), `from_source`, `render(messages, options)`, `render_json(messages_json, options)`. Same context as transformers 5.24: messages (reasoning fields aliased), `tools`/`documents` = null, `add_generation_prompt`, the seven named special tokens, extra variables last |
| Limits (ADR-0020) | `ChatTemplateLimits` | `max_steps` (minijinja fuel, default 2,000,000; also refuses big allocations up front), `max_output_bytes` (default 8 MiB), `max_time` (default 2 s). `shim/src/budget.rs` checks time and output in everything that prints, serializes (`tojson`) or measures a value, and after every call; the exact output check is at the end. All give `ResourceExhausted` |
| Hostile templates | `shim/src/template_source.rs`, `shim/src/measure.rs` | A model folder is not trusted. **Source:** at most 64 KiB, 500 operators and operands on one path of the syntax tree and 500 `elif` (minijinja recurses once per operator); more is `ParseError`. **Values:** checks added to the compiled template measure each list and dict where it is made: at most 200 levels (`ResourceExhausted`), at most 262,144 items or one per byte of the request (`ResourceExhausted`), no lazy views (`+` gives a plain list, and the sizes of the last 8 lists are remembered, so a list that grows in a loop is cheap), and no namespace, macro, function or `loop` object inside a list, a dict or a namespace (`InvalidArgument`). So no value holds itself, and printing, comparing, hashing and dropping stay shallow: the worst cases fit in a 512 KiB stack. Uses minijinja's `unstable_machinery` feature, so an update of minijinja needs a look at `measure.rs` |
| File sizes | `chat_template.cpp`, `shim/src/tok.rs` | `chat_template.jinja` 1 MiB, `tokenizer_config.json` 16 MiB, `tokenizer.json` 128 MiB (the largest we know, Gemma 3, has 33 MB); more is `ParseError` |

Lower bound for the tokens of a text (`min_tokens`, `shim/src/min_tokens.rs`):

| Topic | As built |
|---|---|
| Rule | A byte weighs 1 / (length of the longest vocabulary entry that holds it), so no entry weighs more than 1 and a text has at least as many tokens as it weighs. Exact for digits on Qwen; "bytes / longest token" would give 1/128 of that, because the longest entry is 128 spaces |
| Added tokens, normalization | The tokenizer's own first step cuts out the added tokens (one token each, with the spaces they eat) and normalizes the rest; only then are bytes weighed. So NFC, which can shorten text, does not break the rule |
| Decoder | Plays no part: it works on ids, not on the text |
| Bytes that BPE drops | Weigh 0 (byte-level vocabularies without an entry for some byte, such as SmolLM2) |
| Byte fallback | Every byte outside the vocabulary is one `<0xHH>` token and weighs 1 |
| No bound (returns 0) | Truncation; a pre-tokenizer that removes text or is not known here; models other than BPE; BPE with word-part prefixes or suffixes; BPE without a token for every byte. There a text of any length can fit |

Differences from transformers that remain (none affect the golden corpus):

| Item | transformers | ULIE |
|---|---|---|
| `strftime_now` | Local time | UTC, or a fixed clock from `ChatRenderOptions` |
| `clean_up_tokenization_spaces` | Applied for non-BPE (WordPiece) models only | Not applied; all registry models are BPE, where transformers 5 skips it too |
| Limits | None | See the rows "Limits" and "Hostile templates" |
| Namespace, macro or function inside a list, a dict or a namespace | Allowed | Refused; none of 185 templates of popular models does it |
| Custom tokenizer class (`auto_map` in `tokenizer_config.json`) | Runs the model's code when allowed | Ignored, with one warning in the log |

Tests: `tests/unit/tokenizer/` (99 unit tests: byte-level tokenizer built in memory, streaming of
Tamil and emoji, FFI error paths, template behaviour and limits, hostile templates, the lower bound
against real counts on random texts), the shim's own `cargo test` (not part of ctest) and
`tests/integration/tokenizer/golden_tokenizer_test.cpp` (17 golden tests: 4 models x encode,
decode, chat template, streaming, plus the registry check; skipped with the download command when
the Hugging Face cache is empty).

## Not in v0.1.0

Own BPE (an optional learning item), tool-call and reasoning parsers.

## Decisions

D11, [ADR-0006](../../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md),
[ADR-0020](../../adr/0020-security-model.md).
