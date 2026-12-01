# RFC-0001: Chat template engine: minijinja inside the Rust tokenizer shim

| Field | Value |
|---|---|
| State | Review (proposed; the decision is Santhosh's) |
| Author | Santhosh (drafted with an AI coding agent during T09) |
| Created | 2026-12-01 |
| Last updated | 2026-12-01 |
| Target release | v0.1.0 |
| Affects | tokenizer (`src/tokenizer/`, `src/tokenizer/shim/`), server-api later |
| Changes decisions | ADR-0020 item 3 ("a reused C++ Jinja subset") and the module page's "C++ Jinja subset": the engine becomes minijinja in the Rust shim. D11 / ADR-0006 unchanged |
| Pull request / tracking issue | T09 branch `feat/T09-tokenizer` |

## Summary
Render each model's Jinja chat template with **minijinja** (Rust, Apache-2.0), built into the
tokenizer shim that ADR-0006 already adds. minijinja is written by the author of Jinja2, has a
sandbox, and has a fuel budget that bounds steps and memory. ULIE adds an output-byte cap and a
wall-time cap on top, so every render has the three limits ADR-0020 asks for.

## Motivation
T09's done-check needs chat template output equal to `apply_chat_template` in transformers for
every registry model, with step, output and time limits. Real templates (Qwen3, Llama 3.2) use
`namespace()`, negative slicing (`messages[::-1]`), Python string methods (`.startswith`,
`.split`, `.rstrip`), `tojson`, `raise_exception`, `strftime_now`, loop controls and the
transformers-only `{% generation %}` tag. A small hand-written subset would chase these for weeks.

### Goals
- Byte-exact output against transformers on the golden corpus (T06) for all four registry models.
- Hard limits per render: steps, output bytes, wall time (ADR-0020). Templates from model files only.
- No new language or toolchain in the build.

### Non-goals
- Request-supplied templates (they stay off, ADR-0020).
- Tool-call and reasoning output parsers (later tasks).

## Proposal
`ChatTemplate::from_model_dir(dir)` loads `chat_template.jinja`, else `tokenizer_config.json`
`chat_template`, as transformers 5 does. `render(messages, options)` returns `Result<std::string>`.
Options: `add_generation_prompt`, extra variables as a JSON object (`enable_thinking`,
`date_string`, ...), a fixed clock, and `ChatTemplateLimits {max_steps, max_output_bytes,
max_time}` with defaults 2,000,000 fuel, 8 MiB and 2 s.

## Design details
- Shim C API: `ulie_chat_template_create / _render / _free` in `ulie_tok.h`; the C++ side builds
  the context JSON (messages, `tools`/`documents` = null, `add_generation_prompt`, the seven named
  special tokens, then the extra variables, the same order as transformers).
- Environment matches transformers' `ImmutableSandboxedEnvironment`: `trim_blocks`,
  `lstrip_blocks`, loop controls, no auto-escape, `raise_exception`, `strftime_now` (UTC or a fixed
  clock), a `tojson` equal to `json.dumps(ensure_ascii=False)`, Python methods from
  `minijinja-contrib` `pycompat`, Python `str()` printing (`True`, `None`, `1.0`), and
  `{% generation %}` rewritten to `{% if true %}`.
- Limits: minijinja fuel (about one unit per instruction plus one per 64 bytes created, checked
  before large allocations such as `'x' * 10**12`); an output writer that stops at the byte cap
  and checks the deadline on every write; a final elapsed-time check. Each maps to
  `ResourceExhausted`. One environment per render, so handles stay immutable and thread-safe.
- No panic crosses the C border (`catch_unwind`); every pointer is checked.

### Portability (D23, D31)
| Question | Answer |
|---|---|
| Which backends and devices does it support? | Host only; no device code |
| What is the fallback on a device without that capability? | Not applicable |
| Any vendor calls? Only in `src/backends/`? | No vendor calls |
| Any warp-size or lane-mask assumptions? | None |
| Windows, macOS, arm64 concerns? | Pure Rust, no C code; builds wherever the shim builds |

### Dependencies
| Crate | Version (pinned in `Cargo.lock`) | Licence | Note |
|---|---|---|---|
| minijinja | =3.1.0 | Apache-2.0 | Features: builtins, macros, loop_controls, fuel, serde, preserve_order |
| minijinja-contrib | =3.1.0 | Apache-2.0 | Feature `pycompat` only |
| indexmap (via preserve_order) | 2.x | Apache-2.0 OR MIT | Keeps JSON key order for `tojson` |

## Test plan
| Test | Level | Oracle | Runs in |
|---|---|---|---|
| `GoldenTokenizer.ChatTemplateMatchesHuggingFace/*` (4 models) | golden | HF manifest `chat_template_text` | CPU CI (skips without HF cache), laptop |
| `ChatTemplateLimits.*` (steps, huge allocation, bytes, time, zero limits) | unit | spec (ADR-0020) | CPU CI |
| `ChatTemplate.*` (whitespace, Python methods, tojson, raise, clock, model folder) | unit | transformers behaviour | CPU CI |
| Fuzz target for the template path | fuzz | no crash | Later (ADR-0020 item 2) |

- Golden fixtures or tolerance changes needed? No.

## Rollout and compatibility
Internal interface only; no flag. Reverting means replacing the engine behind `ChatTemplate`.

## Drawbacks and risks
| Risk | Effect | Mitigation |
|---|---|---|
| Jinja2 and minijinja differ on a rare construct | Template output differs from HF | Golden test per registry model; add a corpus prompt per new model family |
| Fuel costs change between minijinja releases | A limit trips earlier or later | Exact pin (`=3.1.0`); headroom in defaults |
| Wall time is checked on writes, not inside a long silent loop | A silent loop runs until fuel ends | Fuel bounds that loop; final elapsed check reports it |

## Alternatives considered
| Option | Pros | Cons |
|---|---|---|
| Hand-written C++ Jinja subset | No dependency | Weeks of Python-compat work; every new template a risk; own sandbox |
| Google minja (C++, MIT, header-only; used by llama.cpp in 2025) | C++, made for chat templates | No step, output or time limits; another vendored C++ library to keep current |
| Python jinja2 | The reference | Python at run time, against D9 |
| **minijinja in the Rust shim** | Mature; sandbox; fuel limits; Rust toolchain already present; Apache-2.0 | Two more crates in the SBOM |

## Prior art
Hugging Face text-generation-inference and mistral.rs render chat templates with minijinja;
llama.cpp used minja; vLLM and SGLang call transformers (Python jinja2).

## Unresolved questions
- Default limit values: measured use on long chats is unknown, to measure in T17.

## Decision
<Filled in by Santhosh only.>

| Field | Value |
|---|---|
| Outcome | |
| Date | |
| Reason | |
| Recorded as | |

## History
| Date | Change |
|---|---|
| 2026-12-01 | Draft opened during T09; implementation built behind `ChatTemplate`, pending this decision |
