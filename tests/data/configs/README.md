# tests/data/configs/

**Owner:** Santhosh · **Status:** in progress (T08, ST6) · **Last updated:** 2026-12-22 · **Applies to:** v0.1.0 (December 2026)

Unchanged copies of public Hugging Face `config.json` / `generation_config.json` files, used by
the config normaliser tests (`tests/unit/models/`). Small text files only; no weights.

| File | Source repo | Revision |
|---|---|---|
| `qwen3-0.6b.config.json`, `qwen3-0.6b.generation_config.json` | `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` |
| `qwen2.5-0.5b-instruct.config.json` | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` |
| `llama-3.2-1b-instruct.config.json` | `unsloth/Llama-3.2-1B-Instruct` (ungated copy of the Meta checkpoint; its `eos_token_id` is a single id) | `5a8abab4a5d6f164389b1079fb721cfab8d7126c` |
| `tiny-qwen3.config.json` | `trl-internal-testing/tiny-Qwen3ForCausalLM` | `92ee0a3c801d3ffbec16626c3b9f5fe60e778253` |
| `tiny-qwen2.5.config.json`, `tiny-qwen2.5.generation_config.json` | `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5` | `edca82771e1fad8f0b7ce110ffe770c682043fec` |
| `tiny-llama-3.2.config.json` | `trl-internal-testing/tiny-LlamaForCausalLM-3.2` | `ca56c655e3da5ec96243a4b470faf767a3085783` |
| `tiny-mistral.config.json` | `trl-internal-testing/tiny-MistralForCausalLM-0.2` | `49f9e51102f6800add4544c2a6b62f3ed895dd5b` |
| `mistral-7b-v0.1.config.json` | `mistralai/Mistral-7B-v0.1` (`sliding_window` 4096) | `27d67f1b5f57dc0953326b2601d68371d40ea8da` |
| `mistral-7b-instruct-v0.2.config.json` | `mistralai/Mistral-7B-Instruct-v0.2` (`sliding_window` null) | `f34bdf28eac2f42ef39caa783a0790ca99ba9bc8` |
| `mistral-7b-instruct-v0.3.config.json` | `mistralai/Mistral-7B-Instruct-v0.3` (vocabulary 32768) | `c170c708c41dac9275d15a8fff4eca08d52bab71` |

Fetched 2026-12-01 from the Hub (the `main` head at that time) without a token; the three
`mistral-7b-*` files on 2026-12-22 (ST6), the same way. Do not edit these files: tests that need
a changed config edit a copy in memory.
