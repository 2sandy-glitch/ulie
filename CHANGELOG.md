# Changelog

All notable changes to ULIE are recorded in this file.

The format follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and ULIE uses
[Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html). Before 1.0, a minor version may
break interfaces; see [docs/developer-guide/releasing.md](docs/developer-guide/releasing.md).

## [Unreleased]

### Added

- INT4 matrix multiply on NVIDIA tensor cores for steps with more than 32 tokens, task T48 (sm_80 and
  newer; other GPUs use the T47 kernels and log why). It rounds the activations to BF16.
- GPTQ and AWQ INT4 checkpoints on the GPU, task T47: the projections stay in 4 bits. New value `int4` for
  `gpu-weight-dtype`; `auto` picks it for such a checkpoint. Checkpoints with an activation order are refused.
- GPTQ and AWQ INT4 checkpoints on the CPU, task T46: `ulie generate` and `ulie serve` load them and
  widen the weights to FP32. Packings that are not built are refused by name.
- GPTQ files with biases of zeros load, task T46: AutoGPTQ up to 0.7.1 wrote one for every quantised layer, for
  example in the official Qwen2 files. Any other value is still refused. The messages for a stored zero point
  of 15 and for a symmetric file with other zero points than 8 now name the likely cause.
- GGUF header parser in safe Rust (RFC-0004, D41, #92): a std-only crate with no `unsafe`
  (`src/loader/gguf/rust/`), called through the Rust shim. Selected with `-DULIE_GGUF_RUST=ON`
  (default OFF while both parsers exist); every GGUF reader test runs against both parsers, and the
  `gguf_diff_fuzz` target checks that they agree.
- GGUF reader hardening (#151): a seed corpus with the known attack patterns on GGUF readers
  (`tests/fuzz/corpus/gguf/`), checked by a unit test in both parsers, and a `cargo fuzz` target for the
  safe-Rust parser alone (`make fuzz-rust`). A header over the 100 MB cap is now refused at the cap
  instead of being read into memory first, and tensor names that share one hash value no longer make
  opening a file slow.
- GGUF files made with a current llama.cpp load, task T44: since December 2026 it writes four dimensions for
  every tensor, and ULIE refused such models. Both parsers now leave out outer dimensions of 1.
- `make rust-lint`: rustfmt and clippy on every Rust crate, also a step of the CI lint job (#151).
- Sliding-window attention on the CPU, task T37: Qwen2 and Qwen3 models with `use_sliding_window`
  now load, and KV blocks that no layer can see any more are freed when every layer has the same
  window.
- Sliding-window attention on the GPU, task T38: the decode, split-KV and prefill kernels see only
  the last `window` keys, so windowed Qwen and Mistral models run with `--device cuda:N`, and the
  GPU engine frees KV blocks outside the window as the CPU one does.
- Mistral through the Llama-layout builder, task ST6: `MistralForCausalLM` (Mistral 7B v0.1,
  v0.2, v0.3) loads on the CPU; `sliding_window` follows transformers (absent: 4096, null: no
  window, a number: every layer) and feeds the T37 sliding-window attention; keys that would make
  ULIE differ from transformers (`attention_bias: true`, `use_sliding_window` or
  `max_window_layers` that contradict the window) are refused. Golden entries `tiny-mistral` and
  `tiny-mistral-swa` (window 3).
- Split-KV decode attention, task ST7 (#65, D48): new setting `split-kv-chunk` (default 256,
  `0` turns it off; `ULIE_SPLIT_KV_CHUNK`, `--split-kv-chunk`) for `ulie serve`. Long decode
  contexts are split into ranges that run in parallel and are merged exactly; on the RTX A4000,
  one-user decode of Qwen3-0.6B at ~3,410 prompt tokens is 2.2x faster.
- Docker images, task ST5 (#9): `docker/Dockerfile.cpu`, `.cuda` and `.rocm` (multi-stage, non-root,
  no model weights, health check on `/ready`), a compose file, `make images` and `make image-test`,
  `scripts/smoke_test.sh`, and a CI job that builds them. The ROCm image is build only.
- GGUF files in the commands, RFC-0009 (T44): `ulie generate`, `serve`, `bench` and `selftest` take a
  llama.cpp GGUF file in `--model` and run it on the CPU in FP32 (architecture `qwen3`). The tokenizer, the
  chat template and the stop ids come from the model's Hugging Face files, in the folder of the GGUF file or
  the one of the new setting `tokenizer` (`--tokenizer`, `ULIE_TOKENIZER`); ULIE checks that the two belong
  together. `ulie selftest --model` is new, and a golden can be one for a GGUF file (`file` and `sha256` in
  its manifest). The results file says in `weights` what a model was read from.
- Decode graphs, task ST1 (#60): new setting `decode-graphs` (`auto`, `on`, `off`; default `auto`:
  on with CUDA, off with HIP; `ULIE_DECODE_GRAPHS`, `--decode-graphs`) for `ulie serve` and
  `ulie bench`. Decode steps are replayed from a CUDA/HIP graph with one launch call; the output
  is the same bits. GPU ops also select the device only when it changes. Qwen3-0.6B BF16 on the
  RTX A4000: 88 -> 103 tok/s for one user, 468 -> 564 tok/s for eight.
- int8 KV cache on the GPU, task ST2 (#70): new setting `gpu-kv-dtype` (`f32`, `int8`; default
  `f32`; `ULIE_GPU_KV_DTYPE`, `--gpu-kv-dtype`) for `ulie serve` and `ulie bench`. Values in
  int8, keys in FP16: 2.6 times the tokens in the same memory; the output can change slightly.
- Admission control, task T40: new setting `admission-kv-percent` (default 400, `0` turns it off;
  `ULIE_ADMISSION_KV_PERCENT`, `--admission-kv-percent`). When the accepted requests may need more KV
  cache than that share of the pool, new ones get 503 + `Retry-After` at once. New counter
  `ulie_request_rejected_total{reason="queue"|"kv"}`.
- Several answers per request, task ST3: `n` up to `max-n` (new setting, default 8, `1` turns it off;
  `ULIE_MAX_N`, `--max-n`) on chat and completions, plain and streamed. The prompt is computed once
  and its KV blocks are shared with copy-on-write; answer `i` equals a single request with
  `seed + i`. `max-queue` and the running and waiting metrics now count answers, not requests.
- Log-probabilities, task ST4: `logprobs` / `top_logprobs` on chat and `logprobs: N` on completions,
  plain and streamed, up to 20 tokens per position. Values are the log-softmax of the raw logits,
  before temperature and the other sampling settings. New setting `logprobs` (default `on`,
  `ULIE_LOGPROBS`, `--logprobs`); `off` refuses such requests.
- Quality report tool, task T50 (#58): `ulie-quality` in `tools/quality/` compares a model with
  quantised weights to its original on WikiText-2: KL divergence, top-1 agreement and perplexity.
  The quantised model may also be a GPTQ or AWQ checkpoint, or a GGUF file (on the CPU).
  The original's pass is stored in a file, so the two models never have to fit on a card together.
  Runs on the CPU and with CUDA, compiles with HIP; not part of the `ulie` program.

- Memory plan, task T49 (D32): before `ulie serve` loads a model on a GPU it logs what the weights, the
  KV cache and the workspace need, how much is free and the largest KV cache that fits. A model that
  cannot fit is refused at once with settings that fit; before, WSL2 ran it from system memory.

### Changed

- Exit code 5 for a model or KV cache that does not fit in memory at start, on the CPU and the GPU; it was
  4 or 1 (T49).
- A chat template is compiled once, when the model loads, and no longer in every render: a short
  chat renders about 6 times faster.
- A warning in the log when a model names its own tokenizer class (`auto_map`), which ULIE ignores.
- `ulie serve` limits the context to what the KV cache holds and answers longer requests with 400;
  before, they were accepted and failed with 500 (T40).
- `ulie serve` starts one HTTP thread per running and waiting request, so clients over the limits get
  their 503 instead of waiting for a thread (T40).
- INT8 weights on the GPU, task T39 (#50): `gpu-weight-dtype int8` quantises the layer projections while
  a BF16, FP16 or FP32 checkpoint loads. About half the memory of BF16; lossy, never picked by `auto`.
- 16-bit weights on the GPU, task ST8 (#59): new setting `gpu-weight-dtype` (`auto`, `f32`, `bf16`,
  `f16`; default `auto`, `ULIE_GPU_WEIGHT_DTYPE`, `--gpu-weight-dtype`) for `ulie serve` and
  `ulie bench`. `auto` stores the projection, embedding and LM-head weights in BF16 when the GPU
  has BF16 maths, else FP16, else FP32; sums stay FP32. Half the GPU memory for the weights; on the
  RTX A4000, Qwen2.5-3B decode 19.5 -> 28.7 tokens/s and prefill 2.8x faster. `ulie bench` records
  the weight type in `dtype`. This changes the GPU default from FP32; `f32` keeps the old path.
- 16-bit GPU weights load straight from the checkpoint, task ST9 (#169): no FP32 copy in host memory.
  Peak host memory of `ulie serve` with Qwen2.5-3B on the RTX A4000: 12-18 GB before, 0.6 GB now.
- `POST /v1/chat/completions` and `/v1/completions` answer 415 unless the request has
  `Content-Type: application/json`. Before, any web page could use a local server without an API key,
  because a browser sends other types without a CORS preflight. The OpenAI SDKs send the header;
  scripts with `curl -d` have to add it.
- On the CPU, `ulie generate`, `serve`, `bench` and `selftest` compare the FP32 weights and the KV cache with
  the free memory, or the memory limit of the container, before they load a model. One that does not fit is
  refused with exit code 5, and `generate` and `serve` name a setting that fits (RFC-0009). Not on macOS yet.
- Loading a model on the CPU gives back the memory of the model file as it goes, so the peak is no longer
  the FP32 weights plus the file.

### Fixed

- `usage.prompt_tokens_details.cached_tokens` reports the prompt tokens served from the prefix cache;
  it was always 0 (#157).
- A burst of requests during a model step gets 503 for the ones over the limit; some were accepted and
  then failed with 500 (#177).
- A sampled token id that the tokenizer does not have (models pad their output layer) adds no text;
  before, it failed the whole request with 500 (#178).
- A streamed request whose client leaves before the response headers is cancelled at once and gets its
  finish line and metrics; before, the engine ran it to its end and recorded nothing.
- A model whose `eos_token_id` is outside its vocabulary is refused when it loads, with the file and
  the id; before, the id was cut to 32 bits and could stop at the wrong token.
- Prompt text that is sure to be over `max-prompt-tokens` is refused before it is tokenized, with the
  same 400 error; before, 1 MiB of digits cost seconds and hundreds of MiB first.
- A chat template in a model folder can no longer end the process with a stack overflow or run past
  the step, output and time limits, for example inside `tojson`: such templates give an error.
  Template sources over 64 KiB and oversized `chat_template.jinja`, `tokenizer_config.json` and
  `tokenizer.json` files are refused.
- `x is iterable` in chat templates is false for `none` and namespaces, as in Jinja2. Templates that
  test a null `content` this way, such as Qwen3-Coder's, failed or gave a different prompt.
- `ulie generate` refuses `--device cuda:N` and `hip:N` with exit 3; before, it ran on the CPU without
  a message. Its summary line has a new field, `device` (#192).
- `ulie serve` on the CPU says that the KV cache does not fit in memory and stops; before, it crashed.

## [0.1.0] - 2026-12-13

### Added

- Project base structure (2026-11-30): governance, contribution, security and support files; GitHub
  issue forms, PR template, CODEOWNERS, labels and Dependabot config; documentation split by audience
  (getting started, user guide, developer guide, design, RFCs, plan, testing); planned source tree.
- Build system and CI skeleton, task T01 (2026-11-30): CMake presets (`cpu`, `cpu-debug`, `cpu-asan`,
  `cpu-tsan`, `cuda`, `hip`), Makefile, developer build image (`docker/Dockerfile.build`), CI workflow
  that runs only on demand, on labels or on tags (D36), `ulie --version` stub, CUDA/HIP compile stub.
- Pinned third-party libraries, task T02 (2026-11-30): GoogleTest 1.18.0, CLI11 2.7.2,
  nlohmann/json 3.12.0 and cpp-httplib 0.69.0 through FetchContent, each pinned by release archive
  SHA-256; unit tests moved to GoogleTest; a third-party smoke test.
- Core types, task T03 (2026-12-01): `Status`, `Result<T>` and error codes; `DType` with FP16/BF16
  conversions; non-owning `TensorView` with checked sizes and slice, select, transpose, reshape.
- Logger, CLI and config, task T04 (2026-12-01): JSON Lines logger with levels, request id and
  secret redaction; `ULIE_CHECK`; one config key table for flags, `ULIE_*` env vars and a TOML
  config file (precedence default < file < env < flag, unknown keys are errors); `ulie --help`,
  `--print-config`, `--config` and placeholder sub-commands `serve`, `generate`, `doctor`,
  `selftest`, `bench` (exit code 3 until built).
- Guard checks, task T05 (2026-12-01): `scripts/check_vendor_isolation.sh` (no CUDA/HIP/vendor
  include outside `src/backends/`, D31), `scripts/check_golden_lock.sh` (no change under
  `tests/golden/` without Santhosh's approval, D27), a CI `guards` job and `golden-approved` label,
  a pre-commit hook (`make hooks`), `make guards`, `ctest -L guards` tests; sanitizer runs stop
  at the first report (`halt_on_error=1`, `-fno-sanitize-recover=all`).
- Safetensors loader, task T07 (2026-12-01): `ulie::loader::WeightSource` over single or sharded
  safetensors files, memory-mapped read-only with a read fallback; strict header checks (100 MB
  cap, checked arithmetic, no holes or overlaps, dtype allow-list, no duplicate keys); pickle
  checkpoints refused; own SHA-256 with `verify_file` and a pinned-revision manifest for
  Qwen3-0.6B; libFuzzer target behind the new `ULIE_BUILD_FUZZERS` option.
- Config normaliser and architecture registry, task T08 (2026-12-01): `ulie::models::ModelConfig`
  from `config.json` (strict, 1 MiB cap) for Qwen3, Qwen2/2.5 (QKV bias) and Llama 3 (`llama3`
  RoPE scaling); `generation_config.json` recorded but never applied; unknown architectures,
  Mistral (v0.2), sliding window, non-SiLU activations, unbuilt RoPE types and quantized
  checkpoints refused naming the key; weight-name map and `validate_weights`, which lists every
  missing, mis-shaped, wrong-dtype or unexpected tensor.
- Golden-file tools, task T06 (2026-12-01): `tools/golden/make_goldens.py` writes Hugging Face
  reference files (token ids, greedy ids, top-20 and full logits, per-layer activations, near-tie
  steps) for Qwen3-0.6B and tiny random Qwen3, Qwen2.5 and Llama 3.2 models at pinned revisions;
  `check_goldens.py` re-verifies the manifest hashes; pinned requirements; `make goldens`,
  `make goldens-check`. The golden files themselves are committed by Santhosh after review (D27).
- Tokenizer and chat template, task T09 (2026-12-01): Rust C shim over Hugging Face
  `tokenizers` 0.23.2 (`src/tokenizer/shim/`, built by cargo from CMake, `Cargo.lock` committed);
  `ulie::tokenizer::Tokenizer`, a `StreamingDecoder` that never splits a UTF-8 character, and
  `ChatTemplate` with step, output and time limits (ADR-0020). The template engine (minijinja) is
  proposed in RFC-0001 and pending Santhosh's decision. CI and the developer image install a pinned
  Rust toolchain (1.100.1).
- CPU kernels and SIMD dispatch, task T10 (2026-12-01): scalar reference kernels for embedding,
  RMSNorm, RoPE (with Llama 3 frequency scaling), SiLU-mul, residual add, softmax, dot/axpy,
  argmax and BF16/FP16 conversion; AVX2, AVX-512 and NEON variants chosen at run time from CPUID
  and logged per op, with `ULIE_CPU_SIMD` (`cpu-simd`) to force a level; GEMM through OpenBLAS or
  Accelerate (`ULIE_USE_BLAS`) with a blocked C++ fallback; dense causal grouped-query attention.
- CPU forward pass and `ulie generate`, task T11 (2026-12-01): FP32 weight store (BF16/F16 widened
  once at load, tied embeddings), contiguous per-sequence KV cache, Llama-layout decoder layer
  (q/k/v/o bias, Qwen3 QK-norm, RoPE with Llama 3 scaling, causal GQA, SwiGLU) on the CPU kernel
  table, greedy generation with a per-layer trace hook, `ulie generate` (`--prompt`, `--chat`,
  `--max-new-tokens`, `--ignore-eos`; streamed text plus a JSON speed summary; exit 4 on model load
  failure); golden tests for Qwen3-0.6B and tiny Qwen3, Qwen2.5, Llama 3.2. RoPE `inv_freq` now in
  float32 as transformers computes it; the built-in blocked GEMM accumulates in double.
- Paged KV bookkeeping, task T12 (2026-12-01): `ulie::kv_cache` block pool with ref counts and
  LRU free/evictable lists, block tables with copy-on-write fork, deterministic versioned block
  hash (SipHash-2-4, D30) with token compare on hit, staged block-table diffs (D28), CSR int32 page
  table export, scheduler-facing `KvManager` (FR-S11); invariant-checked property test and a
  libFuzzer target.
- Paged attention and paged KV write on CPU, task T14 (2026-12-01): CPU-backend paged KV storage
  (per-layer `[blocks][block_size][kv_heads][head_dim]`, layout owned by the backend, D30), paged KV
  write by slot, paged causal GQA attention through the CSR page table with a double-precision
  oracle; a flattened-batch paged forward (`forward_paged`, mixed prefill and decode);
  `greedy_generate` on the paged cache by default (`ulie generate --kv-cache paged|contiguous`);
  a batched greedy driver. The dense attention now runs one query token at a time on dot, softmax
  and axpy, so paged and contiguous output are bit-identical; with the row-invariant blocked GEMM
  a batch is bit-identical to each prompt alone (OpenBLAS is not row-invariant).
- Token-budget step scheduler, task T13 (2026-12-02): `ulie::scheduler` ported from spike S3
  (vLLM V1 style): request state, serialisable `StepPlan`, running-first then FCFS admission under
  `max_num_batched_tokens` and `max_num_seqs`, chunked prefill, optional long-prefill cap, recompute
  preemption of the latest admitted request, no-evict admission mode, `Executor` seam with a
  `FakeExecutor`; trace replay equal to the S3 oracle step by step and a seeded property test.
- Sampler and stop rules, task T16 (2026-12-01): `ulie::sampler` with an own Philox4x32-10
  (checked against the Random123 vectors) keyed by seed, stream and position (D29); validated
  `SamplingParams`; greedy, temperature, top-k, top-p and min-p in one documented order on FP32
  logits; stop ids, EOS, `max_tokens` and stop strings with hold-back; `ulie generate` flags
  `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--seed` and `--stop`.
- OpenAI-compatible server, task T17 (2026-12-02): `ulie::server` and `ulie serve` with
  `/v1/chat/completions` and `/v1/completions` (plain and SSE with usage chunk and keep-alive),
  `/v1/models`, `/health`, `/ready` and a minimal `/metrics`; strict request validation with
  OpenAI-style errors; bearer API keys (`ULIE_API_KEY`, `--api-key-file`, constant-time compare,
  every route but health and ready); input limits and a bounded queue (503 + `Retry-After`) as
  config keys; disconnect cancels; drain on SIGINT/SIGTERM. Runs the single-sequence CPU path
  (greedy, one request at a time) behind a narrow `EngineChannel` until T15/T16. A pinned
  `openai` SDK test (`tools/sdk-test/`, ctest label `sdk`). The `api-key` config key is
  environment-only; `port` 0 picks a free port.
- Device layer, capability detection and fallback chain, task T19 (2026-12-02): `Device`,
  `DeviceCaps`, `Buffer`, `Stream`, `Event` and a `DeviceRegistry` that always has the CPU and adds
  CUDA/HIP GPUs when a driver is present (no driver: one log line, CPU only); CUDA/HIP
  `GpuDevice` from one source; GPU capability tables for sm_75 to sm_120 and gfx90a to gfx1151;
  an ops registry with per-implementation caps needs and ranks, a logged fallback walk,
  `ULIE_FORCE_IMPL` (`force-impl`) and a dtype check at load; first `ulie doctor` (text and
  `--json`).
- Engine loop with continuous batching on CPU, task T15 (2026-12-07): `ulie::engine::Engine`, one
  engine thread at loop depth 1 over the T13 scheduler, the T14 paged forward and the T16 sampler;
  state rows apart from batch slots; a page-table mirror updated only from staged block-table
  diffs (D28); stop ids, max tokens, cancel, drain and shutdown; `server::BatchEngine` so
  `ulie serve` batches requests; new config key `kv-cache-mib`. A batched request gets exactly
  its single-request tokens with the row-invariant GEMM, also under recompute preemption.
- Metrics and request logs, task T18 (2026-12-07): `ulie::observability` registry (counters,
  gauges, fixed-bucket histograms, Prometheus text); `/metrics` with vLLM-style names (running,
  waiting, KV use, preemptions, token counters, histograms for queue time, prefill time, TTFT,
  inter-token latency, decode time and end-to-end latency); the engine stamps queued, scheduled
  and first-token times; one finish line per request with those timings.
- Chunked prefill switch, task T30 (2026-12-07): `SchedulerConfig::enable_chunked_prefill` and
  the `chunked-prefill` config key (`on`/`off`, default `on`). With chunking off a prompt runs
  whole or waits, and a request longer than `max-num-batched-tokens` is refused with 400. Output
  with chunking on equals output with it off, bit for bit, on CPU.

- Prefix caching, task T31 (2026-12-08): a request whose prompt starts like an earlier one
  reuses the cached KV blocks of that prefix (hash chain, LRU eviction, collision-safe compare).
  New `prefix-caching` config key (`on`/`off`, default `on`) and `/metrics` counters
  `ulie_prefix_cache_queries_total` and `ulie_prefix_cache_hits_total`. Output with the cache on
  equals output with it off, bit for bit, on CPU.
- GPU targets and resource report, task T26 (2026-12-11): CI builds every default CUDA and HIP
  target and reports registers, spills, shared memory and occupancy per kernel; a spill over
  `cmake/gpu_resource_limits.json` fails the job. `make gpu-report` runs the same locally.
- Test kit, task T28 (2026-12-11): `ulie selftest` checks every kernel the device picks against
  its reference and runs golden prompts (`--golden DIR`) on the CPU and every GPU, judged by the
  locked tolerance rules, with the logit error at the golden top-k ids; `ulie doctor --output` and
  `selftest --output` write one results file per machine (schema 1, merged, atomic write).
- Benchmarks, task T29 (2026-12-11): `ulie bench` measures the device's bandwidth and FP32 GEMM
  peak, then kernel bandwidth, batch-1 decode, 512-token prefill and 8 concurrent users through
  the engine, as % of that roofline, each behind a correctness gate; results go to the bench
  section of the results file.

### Fixed

- `ulie doctor` marked a working GPU unusable (#123): it checked every device against all 10 ops,
  while the GPU forward runs 6 through the registry (attention, softmax and sampling are their own
  kernels). A GPU is now checked and listed against the ops its forward runs.
- Engine admission (T15, found in the T18 load check): a burst of requests submitted together
  could fill the queue bound even while running slots were free, so 2 slots with a queue of 2
  accepted only 2 of 8 requests. Free running slots now count before the queue bound.
- Windows build (#110, #120): the Rust tokenizer shim links with the MSVC linker and the same C
  runtime as ULIE, and the Windows system libraries it needs are linked; MSVC builds the tests
  with warnings as errors (#115, #117, #118, #119, #121).
- Tokenizer: opening a directory as `tokenizer.json` gives a clear I/O error on every OS instead of
  an OS-dependent one (#122).
- GPU golden checks enforce the GPU FP32 logits tolerance in the tests and in `ulie selftest`
  (#44, #112).
- Test isolation: each test process uses its own temporary folder and the SDK test environment is
  set up once under a lock, so parallel `ctest` runs no longer collide (#109).
- Phase 0 research, PRD, NFRs, decisions D1-D37 and ADR-0001 to ADR-0025 (2026-11-23 to 2026-11-30).

<!-- Sections to use per release: Added, Changed, Deprecated, Removed, Fixed, Security. -->

[Unreleased]: https://github.com/2sandy-glitch/ulie/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/2sandy-glitch/ulie/releases/tag/v0.1.0
