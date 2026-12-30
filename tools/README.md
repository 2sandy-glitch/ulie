# tools/

**Owner:** Santhosh · **Status:** in progress · **Last updated:** 2026-12-29 · **Applies to:** v0.1.0 (December 2026)

Developer tools. Never needed at run time; the `ulie` binary has no Python dependency.

| Item | Plan |
|---|---|
| Goes here | Hugging Face golden-file script (token ids, logits, per-layer activations), results-JSON schema checker, compatibility-matrix updater |
| Never here | Anything the engine imports or calls at run time |
| Language | Python for HF-side tools (pinned requirements file); C++ where it ships |
| Planned build day | Day 3, 2026-12-02 (T06) |

## Contents

| Folder | What it is | Task |
|---|---|---|
| [golden/](golden/README.md) | Hugging Face golden-file script (`make goldens`), manifest hash check (`make goldens-check`), pinned requirements, model list and prompt corpus | T06 |
| [int4/](int4/README.md) | Independent FP32 reference for GPTQ and AWQ INT4 weights | T46 |
| [sdk-test/](sdk-test/README.md) | Official `openai` Python SDK test against `ulie serve` (`make sdk-venv`, `ctest -L sdk`), pinned requirements | T17 |
| [serve-bench/](serve-bench/README.md) | Same-client speed comparison of `ulie serve` and other OpenAI-compatible servers (1 user and N users) | after T34 |
| [quality/](quality/README.md) | `ulie-quality`: how far a quantised model is from its original (KL divergence, top-1 agreement, perplexity). C++, built with ULIE | T50 |
| [quality/tasks/](quality/tasks/README.md) | Task scores: does a quantised model still solve the maths and coding problems that its original solves? Runs generated code in a closed container | T50 |

Layout: [repository-layout.md](../docs/developer-guide/repository-layout.md)
