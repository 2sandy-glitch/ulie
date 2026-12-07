# Domain 3: Model formats and loading

**Priority:** High · **Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Feeds PRD sections:** Model support; Security; Functional requirements

Scope as given: [brief.md, domain 3](../brief.md). This note holds the analysis. It gives evidence
and a recommendation on **R3 (tokenizer)** and **R7 (model formats)**.

## Plain-English summary
- A **format** is how weights sit in a file. A **backend** is what runs them. Reading a file is the
  easy part. Running its data types fast on every device is the hard part (the brief's point).
- **Safetensors** is simple and safe: 8 bytes of length, a JSON header, then raw bytes. Writing our
  own reader is small, safe and a good learning task. Keep it as the first format.
- **GGUF** is llama.cpp's single-file format with weights, tokenizer and chat template inside. The
  container is easy to read. Its many quantized types are the real cost; they belong to Domain 7.
  Recommendation: support GGUF in v1, but **after** the safetensors path is correct, starting with a
  few types.
- **PyTorch `.bin`/`.pt`** files use pickle, which can run code. Refuse them in the engine. Offer an
  offline Python converter in `tools/`.
- **ONNX, TensorRT engines, MLX:** not input formats for v1. TensorRT engines are locked to one GPU
  type and one TensorRT version. ONNX is a graph for another runtime. MLX is mostly safetensors.
- **Tokenizer:** writing a byte-exact tokenizer for many models is far bigger than it looks
  (llama.cpp's tokenizer code is about 4,900 lines plus about 12,700 lines of Unicode code and
  tables, and handles 65 pre-tokenizer variants). Recommendation: **reuse Hugging Face
  `tokenizers`** behind our own small interface. Writing a GPT-2 BPE yourself stays as an optional
  learning exercise, checked against the library.
- **Downloads and caching:** read the standard Hugging Face cache layout so the engine works with
  files fetched by `hf download`. Pin models by commit hash.

## Questions to answer
- Safetensors format details; sharded checkpoints and index files
- GGUF format: structure, metadata, quant types; should v1 read it?
- PyTorch checkpoints (pickle): why unsafe; refuse or convert?
- ONNX, TensorRT engines, MLX: read, convert, or out of scope?
- Config parsing and weight-name mapping per architecture
- Lazy and memory-mapped loading; load-time targets
- Tokenizer loading (tokenizer.json, sentencepiece) and chat templates
- Checkpoint validation, remote download (Hugging Face Hub), caching and versioning

## Sources
Primary sources used (all checked 2026-11-24):

| # | Source | Used for |
|---|---|---|
| S1 | [safetensors README / spec](https://github.com/huggingface/safetensors) | Format rules, header limit |
| S2 | [safetensors releases](https://github.com/huggingface/safetensors/releases) | Versions, new loaders |
| S3 | [GGUF spec (ggml repo)](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) | GGUF layout, metadata keys, types |
| S4 | [Hugging Face Hub: GGUF](https://huggingface.co/docs/hub/gguf) | Quant type table, bits per weight |
| S5 | [Transformers: GGUF](https://huggingface.co/docs/transformers/main/en/gguf) | How another loader handles GGUF |
| S6 | [vLLM docs: GGUF](https://docs.vllm.ai/en/latest/features/quantization/gguf/) | vLLM's GGUF status and tokenizer advice |
| S7 | [vLLM load config](https://docs.vllm.ai/en/stable/api/vllm/config/load/) and [model_loader API](https://docs.vllm.ai/en/v0.16.0/api/vllm/model_executor/model_loader/) | vLLM `load_format` options |
| S8 | [torch.load docs (2.15)](https://docs.pytorch.org/docs/2.15/generated/torch.load.html) | `weights_only`, `mmap` |
| S9 | [NVD CVE-2025-32434](https://nvd.nist.gov/vuln/detail/CVE-2025-32434) | Pickle risk even with `weights_only=True` |
| S10 | [TensorRT engine compatibility](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html) | Engine portability limits |
| S11 | [MLX saving and loading](https://ml-explore.github.io/mlx/build/html/usage/saving_and_loading.html) | MLX file formats |
| S12 | [ONNX Runtime generate() API](https://onnxruntime.ai/docs/genai/) | ONNX GenAI scope |
| S13 | [HF tokenizers releases](https://github.com/huggingface/tokenizers/releases) and [bindings folder](https://github.com/huggingface/tokenizers/tree/main/bindings) | Versions, official bindings |
| S14 | [mlc-ai/tokenizers-cpp](https://github.com/mlc-ai/tokenizers-cpp) and [its commits](https://github.com/mlc-ai/tokenizers-cpp/commits/main) | C++ wrapper over HF tokenizers + sentencepiece |
| S15 | [sentencepiece releases](https://github.com/google/sentencepiece/releases), [tiktoken releases](https://github.com/openai/tiktoken/releases) | Versions |
| S16 | llama.cpp source: [`include/llama.h`](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h), [`src/llama-vocab.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-vocab.cpp), [`src/unicode.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/unicode.cpp), [`ggml/src/gguf.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/gguf.cpp), [`gguf-py/gguf/constants.py`](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py), [LICENSE](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) | Tokenizer size, GGUF reader size, licence |
| S17 | [llama.cpp `common/jinja` README (Debian mirror)](https://sources.debian.org/src/llama.cpp/7965%2Bdfsg-1/common/jinja/README.md) | C++ Jinja engine for chat templates |
| S18 | [huggingface_hub: manage cache](https://huggingface.co/docs/huggingface_hub/guides/manage-cache) | Cache layout, revision pinning, verify |
| S19 | [syoyo/safetensors-cpp](https://github.com/syoyo/safetensors-cpp) | Existing header-only C++ reader |
| S20 | Qwen2.5 and GPT-2 `tokenizer.json` from the Hub ([Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)) | Real normalizer and regex requirements |

## Findings

### F1. Format versus backend
The brief is right that a format and an execution backend are separate. Evidence from other
engines:
- vLLM reads GGUF, but says its GGUF support is "highly experimental and under-optimized" and is now
  an out-of-tree plugin (`vllm-gguf-plugin`) [S6] (checked 2026-11-24).
- Transformers reads GGUF but, for most architectures, **dequantizes every weight at load** and
  runs a plain dense model. Only Qwen3.5 (and its MoE) keep packed weights, through a Hub kernel
  [S5] (checked 2026-11-24).

So "we load format X" says nothing about speed. Each format needs (a) a reader and (b) kernels for
its data types on each backend. (a) is this domain. (b) is Domain 7 and Domain 1.

### F2. Formats compared

| Format | What is inside | Code execution risk | Who uses it | Read cost for us | Run cost for us |
|---|---|---|---|---|---|
| Safetensors | Tensors + string metadata; no config, no tokenizer | None by design [S1] | HF Hub default; Transformers, vLLM, SGLang, MLX, candle [S1] | Small (own reader, ~300-500 lines estimated) | fp32/fp16/bf16 are the normal path; GPTQ/AWQ/FP8 stored as extra tensors |
| GGUF | Tensors + typed metadata + tokenizer + chat template, one file [S3] | None by design (no code); parser must still be hardened | llama.cpp, Ollama, LM Studio, GPT4All [S4] | Small to medium (ggml's reader is 1,742 lines [S16]) | High: 30+ quant types, each needs dequant/matmul kernels [S3][S4] |
| PyTorch `.bin`/`.pt` | Pickle stream + tensor storages | **Yes**: pickle can run code [S8][S9] | Older HF repos | Needs a pickle VM; unsafe | Same as safetensors after loading |
| ONNX | Full compute graph + weights | Low (protobuf), but custom ops | ONNX Runtime, ORT GenAI [S12] | Large: a graph format for another runtime | Means writing a graph executor |
| TensorRT engine (plan) | Compiled kernels for one GPU + TRT version [S10] | Plans must be trusted [S10] | TensorRT, TensorRT-LLM | Not readable by anything but TensorRT | Only via TensorRT |
| MLX | MLX saves npy/npz/**safetensors**/GGUF [S11]; mlx-lm models are safetensors with MLX quant tensors (unverified detail) | As safetensors | Apple Silicon | Free once safetensors works | Needs MLX quant kernels; Apple out of scope (R5) |

### F3. Safetensors in detail
Facts from the spec [S1] (checked 2026-11-24):
- First 8 bytes: little-endian u64 `N`, the header length.
- Next `N` bytes: UTF-8 JSON. It must start with `{` and may be padded with spaces.
- Each entry: `dtype`, `shape`, `data_offsets: [begin, end]` relative to the data area.
- Optional `__metadata__`: string-to-string map only.
- Rules a reader should enforce: header at most 100 MB; no duplicate keys; the data area is fully
  covered with no holes; ranges never overlap; little-endian; row-major; no strides. Values are not
  checked (NaN/Inf allowed).
- Sharded models use `model.safetensors.index.json` with a `weight_map` from tensor name to shard
  file (standard HF convention; the PRD already plans for it).

Library state (checked 2026-11-24) [S2]:
- Latest stable is **v0.8.0** (9 Jun 2026): adds a `pread` backend, direct load to Apple MPS,
  FNUZ fp8 types. **v0.9.0-rc.1** (23 Sep 2026) adds a prefetch loader for `pread` and CUDA. The
  release note claims load times "~60x faster" for big models; this is the vendor's claim, not
  measured by us.
- The reference library is Rust with Python bindings. There is no official C/C++ API.
- A community header-only C++ reader exists: [syoyo/safetensors-cpp](https://github.com/syoyo/safetensors-cpp),
  MIT, fuzz-tested, 100 MB header limit, BF16/FP16 helpers [S19]. Its README lists mmap both as a
  feature and as a TODO, so its mmap status is unclear (unverified).

What this means: the format is small enough that our own reader is a good learning task (parsing,
bounds checks, mmap, fuzzing) at low risk. The PRD's FR-M3 / NFR-S2 are well placed.

### F4. GGUF in detail
Facts from the spec [S3] (checked 2026-11-24):
- Header: magic `GGUF`, `version` (u32, current **3**, matches `GGUF_VERSION 3` in ggml's
  `gguf.h` [S16]), tensor count (u64), metadata count (u64).
- Metadata: typed key/values (ints, floats, bool, string, arrays).
- Tensor info: name (≤ 64 bytes), up to 4 dims, `ggml_type`, offset. Data aligned to
  `general.alignment` (default 32).
- Little-endian by default. Big-endian files exist and "there is no reliable way to detect" them.
- Key metadata: `general.architecture` (e.g. `llama`, `qwen2`), `<arch>.*` hyperparameters,
  `tokenizer.ggml.*` (model type, tokens, scores, merges, special ids), optional
  `tokenizer.huggingface.json`, `tokenizer.chat_template`.
- Types: F32/F16/BF16, legacy Q4_0…Q8_1, K-quants Q2_K…Q8_K, IQ1_S…IQ4_XS, TQ1_0/TQ2_0, MXFP4,
  NVFP4 and more. The spec says the list changes over time [S3]. The Hub lists bits per weight,
  e.g. Q4_K = 4.5, Q6_K = 6.5625 [S4].

Costs and traps:
- **Reading** the container is easy. ggml's whole reader (`gguf.cpp`) is 1,742 lines incl. writer
  and checks; MIT licence [S16] (checked 2026-11-24).
- **Names differ from HF**: GGUF uses llama.cpp names (`blk.N.attn_q.weight` style), so the weight
  map per architecture needs a second table.
- **Layout may differ from HF**: llama.cpp's converter has historically permuted Llama Q/K weights
  for its RoPE layout. I could not confirm the current code (the converter has been split into a
  `conversion/` package), so this is **unverified** and must be tested with a logits comparison.
- **Tokenizer**: vLLM advises using the base model's HF tokenizer, not the one inside the GGUF,
  because GGUF tokenizer conversion "is time-consuming and unstable" [S6].
- **Architecture breadth**: gguf-py lists about 180 architecture ids (my count of `MODEL_ARCH.*`
  in `constants.py`) [S16]. We would support only those in our registry.
- **Kernels**: each quant type needs dequant + matmul code per backend. That is Domain 7's call.

Why GGUF matters for this project's goals:
- Goal 1 (CPU) and the 14 GB RAM laptop: GGUF Q4_K/Q8_0 files are the common way people run
  7B-class models on CPUs.
- R13 (benchmark against llama.cpp): running the **same GGUF file** in both engines is the fairest
  CPU comparison.
- Usefulness: "loads the files people actually download" is visible value.

### F5. PyTorch pickle checkpoints
- `torch.load` now defaults to `weights_only=True`, which limits unpickling to tensors and basic
  types, and still warns "Never load data from an untrusted source" [S8] (checked 2026-11-24).
- Even `weights_only=True` was bypassable: CVE-2025-32434 allowed remote code execution in PyTorch
  ≤ 2.5.1; fixed in 2.6.0 [S9] (checked 2026-11-24).
- vLLM's default `load_format="auto"` tries safetensors and **falls back to `.bin`** [S7]. That is
  convenient but widens the attack surface.
- In a C++ engine, reading pickle means writing a pickle virtual machine. No value, real risk.

### F6. ONNX, TensorRT engines, MLX
- **TensorRT plans** are, by default, tied to the TensorRT version and the GPU type they were
  built on; compatibility modes exist but "can have lower throughput and/or higher latency", and
  plans should only come from trusted sources [S10] (checked 2026-11-24, TensorRT 11.5 docs). It is
  an output of a build step, not a portable model format.
- **ONNX**: ORT's generate() API (preview) runs the whole generation loop (tokenizer, KV cache,
  sampling) on ONNX graphs [S12]. Supporting ONNX means running someone else's graph, which is the
  opposite of this engine's design. Version of ORT GenAI: unverified (releases page not reachable).
- **MLX** saves npy, npz, safetensors and GGUF [S11]. Apple Silicon is not a target (R5 pending),
  and we have no Mac to test on.

### F7. Config parsing and weight mapping
- HF `config.json` gives `architectures`, sizes, RoPE settings, norm epsilon. The PRD's FR-M4,
  FR-M9, FR-M10 already cover this. A JSON library is needed anyway (e.g. nlohmann/json; licence
  and version not checked here).
- Weight mapping per architecture: HF name → internal slot, with known variations (tied
  embeddings, Qwen QKV bias, fused vs split QKV/gate-up). The same table should accept a GGUF name
  column (F4).
- Report missing and extra tensors by name, and check dtype × shape = byte length (NFR-S2).
- `generation_config.json` holds default sampling settings and EOS ids; worth reading (standard HF
  file; not separately verified here).

### F8. Loading: mmap, lazy loading, sharding
- `mmap` lets the OS page weights in on demand; PyTorch offers the same (`torch.load(mmap=True)`
  loads storages lazily) [S8].
- For GPUs, the newer safetensors releases add `pread` and prefetch loaders because plain mmap →
  device copy is slow for large models [S2]. vLLM offers many loaders for the same reason:
  `safetensors`, `gguf`, `runai_streamer` (also S3/GCS), `tensorizer`, `fastsafetensors`,
  `sharded_state`, and more, changing between versions [S7] (checked 2026-11-24).
- Tensor-parallel sharding at load time is slicing: the safetensors API exposes `get_slice` for
  this [S1].
- For this project (≤ 8B models, T4 16 GB), plain mmap + pinned staging buffer + async copy is
  enough. A faster loader is a nice measured optimisation later, not a v1 need.

### F9. Tokenizers: what an exact tokenizer really needs
Real requirements read from the Hub files [S20] (checked 2026-11-24):
- **GPT-2**: byte-level BPE, regex pre-tokenizer, no normalizer.
- **Qwen2.5**: BPE, 151,643 vocab + 22 added tokens; **NFC normalization**; a regex with Unicode
  classes `\p{L}`, `\p{N}`, a case-insensitive group and a lookahead `\s+(?!\S)`; then ByteLevel.
  `std::regex` has no `\p{..}` classes, so C++ needs PCRE2/ICU or hand-written matchers, plus
  Unicode NFC tables.

What a mature C++ engine needed to do it itself (llama.cpp, MIT, checked 2026-11-24) [S16]:
- 8 tokenizer families in `llama.h` (SPM, BPE, WPM, UGM, RWKV, PLaMo-2, PLaMo-3, test).
- `llama-vocab.cpp` is 4,854 lines; `unicode.cpp` 1,685 lines; `unicode-data.cpp` 11,019 lines of
  tables.
- 65 distinct pre-tokenizer type ids, chosen by about 100 string checks on `tokenizer.ggml.pre`.
  Each new model family tends to add one.

Reusable libraries (checked 2026-11-24):

| Library | Version | Licence | Language / API | Notes |
|---|---|---|---|---|
| HF `tokenizers` | Stable **v0.23.3** (9 Oct 2026, Python; Rust crate: 0.23.2); **v1.0.0-rc.5** (20 Nov 2026) [S13] | Apache-2.0 | Rust; official bindings: Python, Node, wasm only [S13] | The reference for `tokenizer.json`. 1.0 RCs trim the Rust API and fix "about a dozen" encode/decode differences, so pin a version |
| mlc-ai `tokenizers-cpp` | No tagged releases; last commit 20 May 2026 [S14] | Apache-2.0 | C++ API over HF tokenizers (Rust, via a C shim) + sentencepiece | Needs a Rust toolchain at build time; tested on Linux, Windows, iOS, Android, web [S14]. Used by MLC-LLM |
| sentencepiece | **v0.2.3** (5 Nov 2026) [S15] | Apache-2.0 | C++ | For older Llama/Mistral/T5 `tokenizer.model` files |
| tiktoken | **0.14.0** (17 Aug 2026) [S15] | MIT | Python package (Rust core, per its repo; no C API found) | Mainly OpenAI models; their Hub repos usually also ship `tokenizer.json` (unverified per model) |
| llama.cpp vocab | rolling | MIT | C++, but tied to GGUF metadata and llama.cpp internals | Good reference code, hard to lift out |
| Own BPE | – | ours | C++ | GPT-2 is a fair learning task. Many families = years of edge cases (above) |

Chat templates:
- Models ship Jinja templates in `tokenizer_config.json` (or `tokenizer.chat_template` in GGUF [S3]).
- llama.cpp moved from Google's `minja` to its own `common/jinja` engine, "a Jinja template engine
  implementation in C++, originally inspired by huggingface.js's jinja package" [S17]. The exact
  switch date is unverified. Either is reusable C++ (MIT for llama.cpp; minja's licence not checked).

### F10. Download, caching, versioning, validation
From the huggingface_hub docs (v2.4.0 docs, checked 2026-11-24) [S18]:
- Cache root `~/.cache/huggingface/hub` (or `HF_HOME` / `HF_HUB_CACHE`).
- Layout: `models--<org>--<name>/{refs, blobs, snapshots/<commit>/, trees}`. Snapshots are
  symlinks to content-addressed blobs. On Windows without symlinks, files are copied into
  `snapshots/` instead.
- `refs/main` holds the commit hash; pinning a commit hash makes every file come from one commit.
- `hf cache verify <repo>` checks cached files against Hub checksums.
- Xet storage now deduplicates blobs across repos; older clients (including llama.cpp) "keep
  reading and downloading normally" because they follow symlinks.

Implications: if the engine resolves `<repo>@<commit>` to `snapshots/<commit>/` it gets caching,
versioning and verification from standard tools for free. An own downloader (HTTPS GET of
`/resolve/<rev>/<file>` with redirects, resume and checksums) is possible later but is plumbing,
not learning.

## Options

### Formats (R7)

| Option | Effort | Performance | Portability / reach | Learning value | Notes |
|---|---|---|---|---|---|
| A. Safetensors only (D-earlier) | Low | Good for fp16/bf16 | HF models only; weak CPU story | Medium | Leaves out the files CPU users have |
| B. Safetensors + GGUF from day one (brief) | High early | GGUF needs quant kernels to pay off | Best reach | High | Splits focus before the core works; GGUF tokenizer path is fragile [S6] |
| **C. Safetensors first, GGUF reader in a later v1 phase, few types first** | Medium, staged | Same as A, then B for chosen types | Good | High (container + quant formats) | GGUF types follow Domain 7's quant plan |
| D. Also ONNX / TensorRT / MLX / pickle | Very high | – | – | Low for this project | Each is either unsafe, non-portable or another runtime |

### Tokenizer (R3)

| Option | Effort | Correctness risk | Build / portability | Learning value |
|---|---|---|---|---|
| A. Own BPE for all families (D-earlier) | High and open-ended (F9) | High: every family adds regex/normalizer/special-token edge cases | Pure C++ | High at first, then repetitive |
| **B. Reuse HF `tokenizers` via a C ABI, behind our own `Tokenizer` interface** | Low-medium (shim + build) | Low: it is the reference | Adds Rust toolchain at build time; still one binary, no Python at run time | Medium (FFI, build systems) |
| B1. …through `tokenizers-cpp` | Lowest | Low | Same; community project, no releases [S14] | Low-medium |
| B2. …through our own ~100-200 line Rust `extern "C"` shim (estimate) | Low | Low | Same; we control the pinned version | Medium |
| C. If R1 picks a Python server: Python `tokenizers` in the server | Lowest | Low | Needs Python at run time | Low |
| D. B as default + own GPT-2 BPE as a learning milestone, tested against B | B + a few days | Low (default is B) | Same as B | High where it counts |

## Recommendation

### R7 (model formats): **Option C.** Confidence: **medium-high**.
- v0.1: own safetensors reader (mmap, sharded index, strict validation, fuzzing). Keep FR-M3.
- GGUF becomes **Should for v1.0**, not "Later": read the container and metadata, map
  `blk.*` names, and run a small set of types first (F16/BF16, Q8_0, then Q4_K), on the CPU path
  first. The exact type list and kernel order are Domain 7's decision.
- For GGUF models, take the tokenizer from the matching HF repo by default (as vLLM advises [S6]);
  reading `tokenizer.ggml.*` is a later extra.
- Pickle: refuse in the engine (keep FR-M13). Ship `tools/convert_to_safetensors.py` that runs
  offline with a current PyTorch (≥ 2.6, `weights_only=True`) and prints a trust warning.
- ONNX, TensorRT plans, MLX: **out of scope** as input formats. TensorRT could reappear only as a
  backend (Domain 1), never as a format we read.
- Why not B: the brief's "Safetensors and GGUF initially" is right on reach, but GGUF's value
  comes from its quant kernels, which do not exist until Domain 7 work lands. A GGUF reader that
  dequantizes everything to fp16 would be the Transformers legacy path [S5]: it loads but brings
  no memory win.
- Why medium-high, not high: depends on Domain 7 (which quant formats) and R5/R1.

### R3 (tokenizer): **Option D** (reuse HF `tokenizers` as the default, own GPT-2 BPE only as a
learning exercise). Confidence: **high** for "reuse as the default"; **medium** for B2 over B1.
- Default: HF `tokenizers` (pinned version) behind an internal `Tokenizer` interface
  (`encode`, `decode`, `decode_stream`, special tokens). Prefer our own small Rust C-ABI shim (B2)
  so we pin the exact HF version during the 1.0 API churn [S13]; `tokenizers-cpp` (B1) is the
  fallback if the shim costs more than about two days. Add sentencepiece only when a target model
  has only `tokenizer.model`.
- Learning: an own byte-level BPE for GPT-2 is a fine M1 exercise. It must pass the same corpus
  test against the library (NFR-C5). It is never the default path for other families.
- Keep own code where it adds value: streaming detokenization that holds back split UTF-8
  (FR-M17), stop-string handling, and the token-id conformance test suite.
- Chat templates: reuse a C++ Jinja engine (llama.cpp `common/jinja`, MIT, or minja) instead of
  hand-writing per-family templates; R6 may widen the model list and every family has its own
  template. Confidence medium.
- This holds whatever R1 decides: with a Python server, the same library is used from Python.
- Why the earlier decision does not hold: D6 accepted "tokenizer by hand" as plumbing cost. F9
  shows it is not small plumbing: it is the part of llama.cpp that grows with every new model,
  and bugs in it silently change model output. The brief's "reuse unless there is a compelling
  reason" applies; learning value is kept by option D.

### Reuse / abstract / build

| Component | Approach | Choice | Why |
|---|---|---|---|
| Safetensors reader | **Build** | Own C++ reader, mmap, strict checks, libFuzzer | Small spec, security-relevant, good learning; safetensors-cpp as a reference |
| Sharded index (`*.index.json`) | Build | Part of the reader | Trivial once the reader exists |
| JSON parsing | Reuse | A mature C++ JSON library | Not worth writing |
| Weight loader interface | **Abstract** | `WeightSource` (safetensors, GGUF) → named tensors + dtype + layout | Lets formats and backends vary separately (brief's key point) |
| Weight-name mapping | Build | Per-architecture table in the model registry (HF and GGUF columns) | Core of model support (Domain 2) |
| Config parsing | Build | `config.json` + `generation_config.json` → typed `ModelConfig` | Small, model-specific |
| GGUF container reader | Build (or reuse ggml `gguf.cpp`, MIT) | Own reader preferred for learning; ggml's as reference/oracle | ~1.7k lines in ggml; spec is clear |
| GGUF quant kernels | Defer | Domain 7 decides types and order | Run cost lives there |
| Tokenizer | **Reuse + abstract** | HF `tokenizers` (pinned) via C ABI, behind `Tokenizer` interface | Reference implementation; F9 |
| sentencepiece | Defer (reuse when needed) | Google sentencepiece | Only for models without `tokenizer.json` |
| tiktoken-style | Skip | – | Target models ship `tokenizer.json` |
| Own BPE | Build (optional, learning) | GPT-2 only, tested against HF | Learning value without correctness risk |
| Streaming detokenizer, stop strings | Build | Own | Serving-specific, small, testable |
| Chat templates | Reuse | C++ Jinja engine (llama.cpp `common/jinja` or minja) | Every family differs |
| Pickle checkpoints | Skip in engine | Offline Python converter in `tools/` | Code execution risk [S9] |
| ONNX / TensorRT plans / MLX | Skip | – | Another runtime / non-portable / no target hardware |
| Download | Defer | Use `hf download`; engine reads HF cache layout | Free caching, pinning, verify [S18] |
| Cache and versioning | Reuse | HF cache layout, commit-hash pinning | Standard tools work on it |
| Checkpoint validation | Build | Header checks + optional SHA-256 vs Hub; `hf cache verify` in docs | Security (Domain 13) |
| Fast GPU loading (pread/prefetch) | Defer | Measure first; mmap + pinned staging for v1 | Models ≤ 8B on T4 |

## Impact on the PRD

Requirements to change or add (draft PRD `prd/model-support.md`, `prd/security.md`):

| ID | Change |
|---|---|
| FR-M3 | Keep (own safetensors reader, v0.1). Add: enforce every spec rule (100 MB header, no holes, no overlap, dtype × shape = bytes, offsets in file). |
| FR-M5 | Change: "Tokenizer from `tokenizer.json` through Hugging Face `tokenizers` (pinned version) behind an internal interface; ids identical to HF on the NFR-C5 corpus." Settles R3. |
| FR-M5a (new, Could) | Own byte-level BPE for GPT-2 as a learning milestone, passing the same corpus test. |
| FR-M7 | Move from "Later" to "Should" (v0.13): general Jinja chat templates via a reused C++ Jinja engine; FR-M6's built-in templates become test fixtures. |
| FR-M13 | Keep. Add `tools/convert_to_safetensors.py` (offline, PyTorch ≥ 2.6, trust warning). |
| FR-M14 | Change: engine accepts a local directory **or** `<repo>[@commit]` resolved inside the HF cache (`snapshots/<commit>`); downloading stays with `hf download`. |
| FR-M15 | Change from "Later" to "Should (v1.0, after the CUDA fp16 path)": GGUF reader (v3, little-endian), name mapping, types F16/BF16/Q8_0 then Q4_K; tokenizer from the matching HF repo. Settles R7. |
| FR-M18 (new) | `WeightSource` abstraction: format readers produce named tensors with dtype and layout; backends never parse files. |
| FR-M19 (new) | Read `generation_config.json` for default sampling and EOS ids. |
| NFR-S2 | Extend to the GGUF parser (fuzz both readers). |
| Non-goals | Add: ONNX, TensorRT plans, MLX and pickle are not input formats in v1. |

Risks:
- HF `tokenizers` 1.0 is in release candidates; the Rust API is still being trimmed [S13]. Pin
  and test on upgrade.
- Adding Rust to a C++ build (Windows MSVC, cross builds) may cost more than expected; fallback is
  `tokenizers-cpp`, which already handles Windows [S14].
- GGUF Q/K layout and naming differences may cause silent wrong output; only a logits comparison
  against llama.cpp catches them.
- GGUF types keep changing [S3]; support a fixed list and reject the rest with a clear error.
- Disk on free GPU hosts (Kaggle/Colab) may limit model size and caching (not checked here).

Open questions for the owner:
- Is learning to write a tokenizer important enough to keep the optional GPT-2 BPE milestone?
- Is a Rust toolchain in the build acceptable (it affects R1 / D6's "one language")?
- Which GGUF types first: this depends on Domain 7's quant plan.
- Should the engine ever download models itself, or always rely on `hf download`?
