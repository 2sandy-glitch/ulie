# Domain 14: Testing and benchmarking

**Priority:** Critical · **Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Feeds PRD sections:** Testing and benchmarking; Non-functional

Scope as given: [brief.md, domain 14](../brief.md). This note holds the analysis.

## Plain-English summary
- **Don't build a load generator.** Mature, free (Apache-2.0) tools already measure TTFT, TPOT, ITL and throughput against any OpenAI-compatible server: `vllm bench serve`, SGLang's serving benchmark, NVIDIA AIPerf, and GuideLLM. Pick **one** of them as the single client for every engine, so all engines are measured by the same stopwatch.
- **Correctness is checked against Hugging Face**, the way vLLM's own test suite does it: compare top-token log-probabilities, not just text. Tokenizer ids must match HF exactly.
- **Most tests need no GPU.** Unit, tokenizer, model-vs-HF (tiny models), API, streaming and stop-token tests run on GitHub's standard runners (Linux, Linux ARM, Windows): free and unlimited once the repo is public, a monthly minute allowance while it is private. GPU tests run on a schedule on cheap rented GPUs (about $0.59/hour for a T4 on Modal, with $30/month free credit).
- **A fair comparison needs the same model, GPU, precision, prompts, output length, cache settings and client.** Memory must be compared at the same KV-cache budget, because vLLM grabs 90% of the GPU by default.
- **R13 (who to benchmark against):** keep **vLLM and llama.cpp as must-haves**, add **SGLang as a should-have** (cheap: same client, runs on a T4), and treat **TensorRT-LLM as a one-off "ceiling" run** on a rented L4/A10-class GPU, not a routine comparison. TensorRT-LLM does not officially support the T4 and is Linux-only.
- **What you build yourself** is small but valuable: HF reference fixtures, the streaming/sampling/stop tests, a cold-start timer, a memory sampler, a "fake engine" to check the client is not the bottleneck, and the scripts that save every result with its environment.
- **Honest numbers are the portfolio.** Publishing raw files, configs and losing results earns more trust than a single "faster than vLLM" chart.

## Questions to answer
- Functional test plan: loading, tokenization, generation, streaming, sampling, stops
- Compatibility test plan against the matrix; what CI can cover without GPUs
- Stress tests: 1/10/50/100 users, long context, mixed
- Benchmark method against vLLM, SGLang, TensorRT-LLM, llama.cpp: same model, hardware, precision, context, workload
- Which existing benchmark tools to reuse (vLLM bench, SGLang bench, GenAI-Perf)

## Sources to start from
Primary sources used (all checked 2026-11-24):

| Source | What it gave |
|---|---|
| [vLLM `bench serve` CLI docs](https://docs.vllm.ai/en/latest/cli/bench/serve.html) | Flags, datasets, metrics, goodput |
| [vLLM benchmark CLI guide](https://docs.vllm.ai/en/latest/benchmarking/cli.html) | TPOT / ITL definitions; recommends GuideLLM for production benchmarking |
| [vLLM GPU install docs](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) | Compute capability ≥ 7.5 (T4 ok), Linux only |
| [vLLM tests/models/utils.py](https://github.com/vllm-project/vllm/blob/main/tests/models/utils.py), [test_common.py](https://github.com/vllm-project/vllm/blob/main/tests/models/language/generation/test_common.py) | How vLLM checks itself against HF (`check_logprobs_close`, tiny models) |
| [SGLang bench_serving docs](https://docs.sglang.io/developer_guide/bench_serving.html) | Backends (incl. vllm, trt, lmdeploy), datasets, `--flush-cache`, warm-up |
| [SGLang install docs](https://docs.sglang.io/get_started/install.html) | FlashInfer needs sm75+; CUDA 13 |
| [AIPerf (ai-dynamo/aiperf)](https://github.com/ai-dynamo/aiperf) | Load modes, metrics, Apache-2.0 |
| [GenAI-Perf README](https://github.com/triton-inference-server/perf_analyzer/blob/main/genai-perf/README.md) | "Being phased out ... use AIPerf" |
| [GuideLLM](https://github.com/vllm-project/guidellm) | Sweep / rate profiles, HTML/CSV reports |
| [llama-bench README](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md), [server bench README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/bench/README.md), [perplexity README](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md), [test-backend-ops.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tests/test-backend-ops.cpp) | llama.cpp's own perf, quality (PPL / KL divergence) and per-op backend tests |
| [TensorRT-LLM support matrix](https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html) | Ampere and newer; Linux only; unlisted GPUs = community support |
| [MLPerf Inference rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) | TTFT/TPOT limits, accuracy targets, 600 s minimum run |
| [lm-evaluation-harness API guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/API_guide.md) | Evaluating an OpenAI-compatible server |
| [GitHub-hosted runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners), [runner pricing](https://docs.github.com/en/billing/reference/actions-runner-pricing) | Free CPU runners; GPU runner price |
| [Modal pricing](https://modal.com/pricing), [RunPod pricing](https://www.runpod.io/pricing) | Cloud GPU prices |
| [NVIDIA T4](https://www.nvidia.com/en-us/data-center/tesla-t4/), [NVIDIA L4](https://www.nvidia.com/en-us/data-center/l4/) | Precision support, memory, bandwidth |
| [vLLM v0.6.0 blog](https://vllm.ai/blog/2024-09-05-perf-update), [InferenceX / InferenceMAX](https://inferencex.semianalysis.com/about) | Examples of contested and of open, nightly cross-engine benchmarks |
| PyPI JSON API and GitHub releases API | Current versions (table below) |

## Findings

### F1. Current versions of the tools and engines
All from the PyPI JSON API (`pypi.org/pypi/<name>/json`) and the GitHub releases API, checked 2026-11-24.

| Project | Latest version | Released | Licence | Note |
|---|---|---|---|---|
| [vLLM](https://pypi.org/project/vllm/) | 0.34.0 | 2026-11-16 | Apache-2.0 | Python 3.11–3.14 |
| [SGLang](https://pypi.org/project/sglang/) | 0.5.23 | 2026-10-30 (PyPI), 2026-11-02 (GitHub) | Apache-2.0 | |
| [TensorRT-LLM](https://pypi.org/project/tensorrt-llm/) | 1.3.0 | 2026-11-20 | GitHub API shows "NOASSERTION"; Apache-2.0 per repo is **unverified** | |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) | GitHub "latest release" tag v1.0.0 | 2026-11-13 | MIT | Tag scheme seen via API; not cross-checked on the page |
| [AIPerf](https://pypi.org/project/aiperf/) | 0.14.0 | 2026-11-20 | Apache-2.0 | Python 3.11–3.13 |
| [GenAI-Perf](https://pypi.org/project/genai-perf/) | 0.0.16 | 2025-08-26 | BSD-3 (unverified) | Being phased out in favour of AIPerf |
| [GuideLLM](https://pypi.org/project/guidellm/) | 0.8.1 | 2026-10-08 | Apache-2.0 | Linux/macOS |
| [lm-eval](https://pypi.org/project/lm-eval/) | 0.4.13 | 2026-08-31 | MIT | |

### F2. Benchmark clients compared
| Tool | Command | Talks to | Load modes | Metrics | Output | Notes |
|---|---|---|---|---|---|---|
| **vLLM bench serve** | `vllm bench serve` | Any OpenAI-compatible server (`--backend openai` / `openai-chat`) | Request rate (Poisson or gamma with `--burstiness`), `--max-concurrency`, ramp-up | TTFT, TPOT, ITL, E2EL, percentiles, goodput by SLO (`--goodput ttft:… tpot:…`) | JSON (`--save-result`, `--save-detailed` per request), timeline plots | Datasets: random, sharegpt, burstgpt, prefix_repetition, hf, custom, timed_trace. `vllm bench sweep serve` resets caches between runs. ([docs](https://docs.vllm.ai/en/latest/cli/bench/serve.html), checked 2026-11-24) |
| **SGLang serving bench** | `python3 -m sglang.benchmark.serving` (older name `sglang.bench_serving`) | sglang, vllm, lmdeploy (completions and chat), **trt** (TensorRT-LLM), truss | Request rate, concurrency | Throughput, TTFT, ITL, TPOT, E2E, goodput/SLO attainment | JSON | `--warmup-requests`, `--flush-cache` (vLLM needs `VLLM_SERVER_DEV_MODE=1`). Has a **generated-shared-prefix** dataset, useful for prefix-cache tests. ([docs](https://docs.sglang.io/developer_guide/bench_serving.html), checked 2026-11-24) |
| **AIPerf** (NVIDIA, successor of GenAI-Perf) | `aiperf profile …` | OpenAI chat/completions/embeddings, NIM | Concurrency, request rate, rate + max concurrency, **trace replay** | TTFT, ITL, request latency, output tok/s overall and **per user**, goodput, HTTP timing, GPU telemetry | CSV/JSON, console | Vendor-neutral in practice (plain HTTP). ([repo](https://github.com/ai-dynamo/aiperf), checked 2026-11-24) |
| **GenAI-Perf** | `genai-perf` | — | — | — | — | README: "being phased out … please use AIPerf". **Do not adopt.** ([README](https://github.com/triton-inference-server/perf_analyzer/blob/main/genai-perf/README.md), checked 2026-11-24) |
| **GuideLLM** (vLLM project) | `guidellm benchmark …` | OpenAI-compatible HTTP | synchronous, concurrent, throughput, constant, poisson, **sweep** (finds the max sustainable rate) | Full TTFT / ITL / E2E distributions | JSON/YAML/CSV/**HTML** report | vLLM docs recommend it for production benchmarking. ([repo](https://github.com/vllm-project/guidellm), [vLLM docs](https://docs.vllm.ai/en/latest/benchmarking/cli.html), checked 2026-11-24) |
| **llama-bench** | `llama-bench` | In-process (no server) | Fixed prompt (`-p`, pp) / generate (`-n`, tg) / depth (`-d`) | tokens/s ± std over `-r` repetitions (default 5) | md/csv/json/jsonl/sql | Kernel/engine-level, not serving. Useful for our own `bench` binary design and as llama.cpp's offline number. ([README](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md), checked 2026-11-24) |
| llama.cpp server bench | k6 + xk6-sse | OpenAI chat | k6 scenarios | k6 metrics | k6 | Needs a custom k6 build; reuses vLLM's ShareGPT file. ([README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/bench/README.md), checked 2026-11-24) |

Key point: **all four serving clients speak the OpenAI HTTP API.** If tinyserve exposes `/v1/completions` and `/v1/chat/completions` with SSE streaming and a `usage` field, every one of them works against tinyserve, vLLM, SGLang, llama-server and TensorRT-LLM's `trtllm-serve` (TRT-LLM's OpenAI server is **unverified** here; SGLang's client has a dedicated `trt` backend).

### F3. Metric definitions differ between tools
- vLLM: **TPOT** = (E2E latency − TTFT) / (output tokens − 1), per request, then averaged. **ITL** = time between consecutive streamed chunks. With speculative decoding one chunk can hold several tokens, so TPOT ≠ ITL ([vLLM docs](https://docs.vllm.ai/en/latest/benchmarking/cli.html), checked 2026-11-24).
- MLPerf: TTFT = latency of the first token; TPOT = average interval between all generated tokens ([rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc), checked 2026-11-24).
- AIPerf reports "output token throughput per user" separately from total throughput. Its exact formulas were not fetched (the metrics reference link 404'd): **unverified**.
- Consequence: numbers from two different clients are **not comparable**. Use one client for every engine in one comparison. Also: if an engine batches several tokens into one SSE chunk, ITL looks worse and per-chunk token counts look wrong; clients that count tokens from the client-side tokenizer vs the server's `usage` field can disagree.

### F4. How mature engines test correctness
| Engine | Method | Source |
|---|---|---|
| vLLM | Runs the same prompts through HF `transformers` (`hf_runner`) and vLLM, then `check_logprobs_close`: where generated tokens differ, the top-logprob token sets must still overlap; optional strict mode and near-tie tolerance. Uses tiny models such as `axolotl-ai-co/tiny-mixtral-30m`, `bigcode/tiny_starcoder_py`. | [utils.py](https://github.com/vllm-project/vllm/blob/main/tests/models/utils.py), [test_common.py](https://github.com/vllm-project/vllm/blob/main/tests/models/language/generation/test_common.py) (checked 2026-11-24) |
| llama.cpp | `test-backend-ops`: runs each ggml op on a backend (CUDA, Vulkan, …) and on the CPU with random tensors, compares errors. Quality of quantization: `llama-perplexity` on WikiText-2 plus **KL divergence** against FP16 logits (logit file is huge: 11 GiB for Llama 2, 37 GiB for Llama 3 on WikiText-2). README warns its PPL is not comparable to other projects. | [test-backend-ops.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tests/test-backend-ops.cpp), [perplexity README](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md) (checked 2026-11-24) |
| MLPerf | Accuracy must reach 99% or 99.9% of the FP32 reference (ROUGE scores), and output length must be > 90% of the reference, **before** any performance number counts. | [rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) (checked 2026-11-24) |
| lm-eval-harness | Can evaluate any OpenAI-compatible server (`local-completions`, `local-chat-completions`). "Loglikelihood and MCQ based tasks (such as MMLU) are only supported for completion endpoints", and need `tokenized_requests`. | [API guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/API_guide.md) (checked 2026-11-24) |

Lesson: exact text equality is too strict on GPUs (floating-point order changes with batch size). The industry pattern is **logprob closeness + exact match only on CPU FP32**.

### F5. What each competitor can run on the hardware we can afford
| Engine | Kaggle/Colab T4 (sm75, 16 GB, FP16 only) | Rented L4 (sm89, 24 GB, BF16/FP8) | CPU | Windows | Source (checked 2026-11-24) |
|---|---|---|---|---|---|
| vLLM 0.34 | Yes (min compute capability 7.5) | Yes | Separate CPU build (not checked here) | No (WSL only) | [install](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) |
| SGLang 0.5.23 | Likely: FlashInfer supports sm75, fallback `--attention-backend triton`. Requires CUDA 13; whether the free-tier driver supports it is **unverified** | Yes | Not covered | Not covered | [install](https://docs.sglang.io/get_started/install.html) |
| TensorRT-LLM 1.3 | **Not supported**: matrix lists Ampere, Ada, Hopper, Blackwell; unlisted = community support only. Older docs also said INT4 AWQ/GPTQ need sm ≥ 80 | Yes (Ada: FP16/BF16/FP8/INT8/INT4) | No | No (Linux x86_64/aarch64 only) | [support matrix](https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html) (page dated Sept 2025; the 1.3 page did not render, so **1.3 specifics unverified**) |
| llama.cpp | Yes (CUDA) | Yes | Yes | Yes | known; not re-checked |

Hardware facts: T4 has 16 GB GDDR6, 320+ GB/s, FP16/INT8/INT4, **no BF16** ([NVIDIA](https://www.nvidia.com/en-us/data-center/tesla-t4/), checked 2026-11-24). L4 has 24 GB, 300 GB/s, BF16 and FP8 ([NVIDIA](https://www.nvidia.com/en-us/data-center/l4/), checked 2026-11-24). So **on a T4 all comparisons must be FP16**, and a BF16-trained model run in FP16 can overflow: pick models known to be FP16-safe (for example Qwen2.5 / Llama 3.2 small models; FP16 safety per model is **unverified** and must be tested).

### F6. Fair-comparison lessons from public disputes
- vLLM's v0.6.0 post compared against TensorRT-LLM, SGLang and LMDeploy at their **defaults**, while vLLM ran with a tuned flag (`--num-scheduler-steps 10`). SGLang answered with its own benchmark using different settings ([vLLM blog](https://vllm.ai/blog/2024-09-05-perf-update), checked 2026-11-24; SGLang's reply not fetched: **unverified**). Lesson: state **defaults vs tuned** for every engine.
- SemiAnalysis InferenceMAX (now **InferenceX**) runs vLLM, SGLang and TensorRT-LLM nightly, open source (Apache-2.0 per its v2 article), over several input/output ratios and concurrencies; NVIDIA criticised v1 for testing only concurrency 4–64 ([about](https://inferencex.semianalysis.com/about), [NVIDIA blog](https://developer.nvidia.com/blog/nvidia-blackwell-leads-on-new-semianalysis-inferencemax-benchmarks), checked 2026-11-24). Lesson: show a **curve across concurrency**, not one point; vendors will dispute any single point.
- MLPerf adds two rules worth copying: **accuracy gate before speed**, and **throughput under a latency limit** (Llama 3.1 8B interactive: TTFT 500 ms / TPOT 30 ms; Llama 2 70B interactive: 450 ms / 40 ms), with server runs of at least **600 s** and Poisson arrivals ([rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc), checked 2026-11-24). The standard (non-interactive) 8B limits of 2000 ms / 100 ms come from an NVIDIA page, not the rules file: **unverified**.
- vLLM pre-allocates most GPU memory for KV (`gpu_memory_utilization`, default 0.9 per general knowledge, **unverified** here). So "GPU memory used" from `nvidia-smi` says nothing about efficiency. Compare memory at an **equal KV budget**, or report "max concurrent sequences at context X".

### F7. CI on a budget
| Option | What you get | Price (checked 2026-11-24) | Fit |
|---|---|---|---|
| GitHub standard runners (public repo) | Linux x64, Linux arm64, Windows x64/arm64; 4 CPU, 16 GB RAM, 14 GB SSD | **Free and unlimited for public repos** ([docs](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)) | All CPU tests; covers 3 OS/arch targets |
| GitHub GPU larger runner | Linux 4-core GPU (third-party reports say 1× T4: **unverified**) | $0.052/min Linux ≈ **$3.12/h**; Windows $0.102/min; never free, even public ([pricing](https://docs.github.com/en/billing/reference/actions-runner-pricing)). Search results also showed $0.07/min, so the price is in flux | Too expensive per hour; simplest integration |
| Modal (serverless) | T4 $0.000164/s ≈ $0.59/h; L4 ≈ $0.80/h; A10 ≈ $1.10/h; A100-40G ≈ $2.10/h; **$30/month free credit** on Starter ([pricing](https://modal.com/pricing)) | Per-second billing; callable from a GitHub Action | **Best fit** for scheduled GPU test jobs |
| RunPod pods | L4 $0.44 (community) / $0.69 (secure) per h; RTX 4090 $0.34/$0.89; A100 PCIe $1.19/$2.09; H100 SXM $2.69/$4.39 ([pricing](https://www.runpod.io/pricing)) | SSH box | Best for interactive dev and benchmark sessions |
| Kaggle notebooks | 2× T4; about **30 GPU-hours/week** and 12 h sessions per secondary sources; Kaggle does not publish the quota (**unverified**); notebooks can be pushed/run with `kaggle kernels push` | Free | Free GPU smoke tests and T4 benchmarks; not reliable as gating CI |

Cost sketch (estimate, not a quote): a 15-minute GPU test job twice a week on Modal T4 ≈ 2 × 0.25 h × $0.59 × 4.3 ≈ **$1.30/month**, inside the free credit. A 3-hour monthly benchmark session on a RunPod L4 ≈ **$1.30–2.10**. One TensorRT-LLM ceiling run on an L4 (setup + engine build + runs, say 4 h) ≈ **$2–3**.

## Options

### Option A: How to generate load and measure serving performance
| Option | Effort | Trust / comparability | Learning value | Verdict |
|---|---|---|---|---|
| A1. Write own load generator | High (async HTTP, SSE parsing, Poisson arrivals, percentiles) | Low: reviewers will ask why not a standard tool | Medium | No |
| A2. **`vllm bench serve` (pinned version) as the one client for all engines** | Low | High: the most widely used client; results look like community numbers; goodput, ramp-up, per-request JSON | Medium (reading its source teaches the metrics) | **Primary** |
| A3. SGLang serving bench | Low | High; has `trt` backend and shared-prefix dataset | Medium | Use for its shared-prefix dataset and TRT-LLM native endpoint if needed |
| A4. AIPerf | Low | High, vendor neutral; per-user throughput, trace replay | Medium | Cross-check client (once per milestone) |
| A5. GuideLLM | Low | High; sweep finds the saturation knee; HTML reports | Medium | Optional for SLO sweep reports |
| A6. k6 / Locust | Medium | Medium; LLM metrics must be added by hand | Low | Only for non-LLM HTTP stress (health, auth, overload) if ever needed |

Caveat for A2: installing vLLM pulls PyTorch and CUDA wheels. The client can run on a CPU box or a separate venv; installing the full `vllm` package just for the client is heavy. (Whether a lightweight install of only the bench client exists is **unverified**; fallback is A4 AIPerf, which is a pure-Python client.)

### Option B: Correctness testing
| Option | Effort | Strength | Verdict |
|---|---|---|---|
| B1. Text-only golden outputs | Low | Weak; brittle on GPU | No |
| B2. **HF fixtures: logits (CPU FP32, tight tolerance) + top-k logprob closeness (GPU FP16/BF16), vLLM-style** | Medium | Strong; industry practice | **Yes** |
| B3. Quality metrics: perplexity / KL divergence vs FP16 (llama.cpp method) + a small lm-eval task through the server | Medium | Catches quantization and kernel drift | **Yes**, for output-changing features |
| B4. Statistical sampling tests (chi-square of sampled tokens vs softmax(logits/T) after top-k/top-p masks, fixed seed) | Low–medium | Only way to test sampling correctly | **Yes** |

### Option C: GPU CI
| Option | Monthly cost | Gating? | Verdict |
|---|---|---|---|
| C1. No GPU CI; manual runs only | $0 | No | Too weak once kernels exist |
| C2. GitHub GPU runner on every push | ~$3/h; can reach tens of $/month | Yes | Too costly |
| C3. **CPU CI on every push (free) + scheduled / label-triggered GPU job on Modal + manual release runs on RunPod; Kaggle as free fallback** | ≈ $0–5 | Partly (GPU job required before merge of GPU-touching PRs; nightly-ish otherwise) | **Yes** |

### Option D: Engines to benchmark against (R13)
| Option | Cost | Runs on T4? | What it shows | Verdict |
|---|---|---|---|---|
| D1. vLLM + llama.cpp only (earlier decision) | Lowest | Both yes | Throughput standard + portable C/C++ peer (same language, same CPU/GPU portability goal) | Good base, but leaves the prefix-cache/scheduling reference out |
| D2. All four, routinely (brief) | High: TRT-LLM needs Ampere+, Linux, engine/model build per config | TRT-LLM no | Full picture | Over-scoped for routine runs |
| D3. **vLLM + llama.cpp (must), SGLang (should, routine from the prefix-cache milestone), TensorRT-LLM (could, one-off "ceiling" run on L4/A10)** | Low–medium | 3 of 4 | Same as D2 for the portfolio, at a fraction of the cost | **Recommended** |

## Recommendation

### R13: benchmark targets (confidence: **medium-high**)
**Settle R13 as option D3.** The brief is right that a credible comparison set includes SGLang and TensorRT-LLM; the earlier decision is right that routine comparisons must run on hardware the owner can afford.
- **vLLM: Must, every perf milestone.** Runs on T4 (cc ≥ 7.5) and every rentable GPU.
- **llama.cpp (`llama-server`, FP16 GGUF converted from the same safetensors): Must.** The closest peer by design (C/C++, portable, CPU and GPU). Also the only competitor for CPU and Windows numbers.
- **SGLang: Should, from the prefix-caching milestone.** Marginal cost is near zero (same client, same model, Apache-2.0), and it is the reference for prefix caching (its client ships a shared-prefix dataset). Risk: CUDA 13 on free T4 drivers is unverified; if it fails, run SGLang only on rented L4.
- **TensorRT-LLM: Could, one-off.** Not supported on T4, Linux only, heavy setup. Run it once per major release on a rented L4/A10 as the "NVIDIA ceiling", clearly labelled. Never claim "faster than TensorRT-LLM" from a T4.
- Why not higher confidence: SGLang-on-T4 and TRT-LLM 1.3's exact hardware list were not verified first-hand.

### Test plan (what to test, how)
| Area | Test | Pass rule | Where |
|---|---|---|---|
| Loading | Load each registry model; wrong/missing/corrupt files; dtype and shape checks; mmap vs copy | Clear errors, no crash; weights checksum matches | CPU CI |
| Tokenizer | Ids vs HF `tokenizers` on a fixed corpus (English, Hindi, Tamil, code, emoji, special tokens, whitespace); decode round-trip; chat template output vs HF `apply_chat_template` | **Identical** ids and strings | CPU CI |
| Generation | Logits vs HF fixtures (tiny-random and 0.5B-class models) | CPU FP32 max abs diff ≤ ~1e-4; GPU: vLLM-style top-k logprob overlap, greedy match ≥ 99% of prompts | CPU CI; GPU job |
| Equivalence | Same prompts with batching / paging / prefix cache / graphs on vs off | Exact on CPU FP32; logprob-close on GPU | CPU CI; GPU job |
| Streaming | Concatenated SSE deltas == non-streamed text; UTF-8 multi-byte chars split across tokens; final `usage` chunk; `[DONE]`; client disconnect frees the slot | Byte-identical; no leaked KV blocks | CPU CI |
| Sampling | temperature 0 = greedy; top-k/top-p/min-p masks on fixed logits (deterministic); chi-square on 10k samples; seed reproducibility; repetition/presence penalties vs HF `LogitsProcessor` | Masks exact; chi-square p > 0.01; same seed → same output | CPU CI |
| Stops | EOS; `max_tokens`; stop strings spanning token boundaries; stop string not leaked in output; multiple stop strings; `finish_reason` values | Matches OpenAI semantics | CPU CI |
| Stress | 1 / 10 / 50 / 100 concurrent (`--max-concurrency`), each ≥ 5 min; long context (inputs at 50% and ~95% of max context); mixed (ShareGPT sample + 10% long prompts); overload (offered load above capacity) | 0 errors below capacity; graceful 429/queue above it; KV blocks and RSS return to baseline after; p99 reported | GPU job (small model), release run |
| Soak | 1 hour at moderate load | Memory and block counts flat | Release run |
| Compatibility | Each row of the PRD matrix (OS × backend × model × format × precision) | Row passes the functional suite | CPU CI (OS rows), GPU job/rentals (GPU rows) |

### Benchmark protocol additions (to fold into [benchmarking.md](../../design-history/benchmarking.md))
1. **One client** (pinned `vllm bench serve`) for every engine in a comparison; AIPerf as a cross-check once per milestone. Record the client version.
2. **Client sanity check:** a built-in "fake engine" mode in tinyserve that streams tokens at a fixed rate with no model. If the client cannot measure it accurately at 100 concurrency, the client box is the bottleneck.
3. **Fixed output length** with `ignore_eos` (or the equivalent) for synthetic runs; real-length runs on ShareGPT-style data separately.
4. **Same tokenizer and chat template** for counting tokens; report the server `usage` counts too.
5. **Cache settings declared:** prefix caching off for the main comparison, on for the shared-prefix workload; caches flushed between runs (`vllm bench sweep serve` or SGLang `--flush-cache`).
6. **Defaults and tuned:** report each engine at defaults and at the best settings found in a small, written-down search, with the same search budget for every engine.
7. **Concurrency curve:** 1, 2, 4, 8, 16, 32, 64, 128 for perf curves, plus the brief's 1/10/50/100 stress points; both runs ≥ 5 min (MLPerf uses 600 s; adopt 600 s for headline numbers).
8. **Goodput headline:** max request rate meeting an SLO (scaled for a T4, for example TTFT ≤ 2 s and TPOT ≤ 100 ms on an 0.5–3B model), as in MLPerf. The exact SLO is an owner choice.
9. **Accuracy gate:** no perf number is published for a config that fails the correctness suite or the quality check (PPL/KL within stated limits).
10. **Memory:** compare at an equal KV budget (set vLLM `gpu_memory_utilization` / SGLang `mem_fraction_static` / llama.cpp `--ctx-size` and `--parallel` to the same KV capacity), and report "max concurrent sequences at context X". Sample NVML every 100 ms for peak.
11. **Cold start:** own script measures process start → weights loaded → KV allocated → warm-up/graph capture done → `/health` ready → first token; disk cache state recorded (cold page cache vs warm).
12. **Precision:** FP16 on T4 for all engines. Quantized comparisons only within one format family, and always with quality numbers; GGUF Q4_K_M vs AWQ INT4 is a different category, labelled as such.

### Reuse / abstract / build
| Component | Approach | Choice | Why |
|---|---|---|---|
| Serving load generator | **Reuse** | `vllm bench serve` (pinned), AIPerf as cross-check, GuideLLM optional for sweeps | Mature, Apache-2.0, all OpenAI-compatible; numbers comparable with the community |
| Engine-internal micro-benchmark | **Build** (modelled on `llama-bench`) | `tinyserve-bench`: pp/tg tokens/s, repetitions, JSON/CSV out | Needs internal hooks; small; high learning value |
| Kernel test harness | **Build** (modelled on `test-backend-ops`) | GPU kernel vs CPU twin over a shape grid, error thresholds | Core of the "own kernels" learning goal (R2) |
| HF reference fixtures | **Build** a script, **reuse** HF `transformers`/`tokenizers` as the oracle | `tools/make_reference.py` | Oracle must be the reference implementation |
| Logprob comparison | **Reuse the idea** (vLLM `check_logprobs_close`), re-implement in C++/Python test code | — | Proven tolerance scheme |
| Quality evaluation | **Reuse** | lm-eval-harness via `local-completions`; own PPL/KL script (llama.cpp method) | Standard; needs `/v1/completions` with logprobs |
| Unit/integration test frameworks | **Reuse** | GoogleTest/CTest (C++), pytest + `openai` SDK + httpx (API tests) | Standard; depends on R1 outcome |
| Streaming / sampling / stop tests | **Build** | pytest suites | Engine-specific semantics |
| Stress / soak runner | **Abstract** | Thin script that drives the reused client at set concurrencies and checks server metrics (blocks, RSS) before/after | Glue between reused client and our metrics |
| Fake engine (client sanity) | **Build** | Server flag `--fake-model` | Tiny; guards against measuring the client |
| Cold-start and memory sampler | **Build** | Python script + NVML (`pynvml`) / `rocm-smi` | No tool covers cold start |
| Results store and charts | **Build** | `results/<version>/` + `environment.json` + chart script | Already in protocol |
| GPU CI | **Reuse** services | GitHub Actions (CPU, free on public repos; private repos on GitHub Free get **$12/month of compute**, about 2,000 Linux minutes, [billing docs](https://docs.github.com/en/billing/concepts/product-billing/github-actions), correction 2026-11-27) + Modal (GPU, scheduled) + RunPod (manual) + Kaggle (free fallback) | Cheapest workable mix |
| Cross-engine harness (nightly, many engines) | **Skip** | — | InferenceX already does this at scale; out of budget |
| GenAI-Perf | **Skip** | — | Being phased out |

## Impact on the PRD
**Requirements to add or change** (in [../../prd/testing-and-benchmarking.md](../../prd/testing-and-benchmarking.md) and related sections):
- Settle R13: vLLM and llama.cpp **Must**; SGLang **Should** (from the prefix-cache milestone); TensorRT-LLM **Could**, one-off on L4/A10-class rentals, labelled "NVIDIA ceiling".
- NFR-C2: replace "identical for ≥ 99% of prompts" with a vLLM-style rule (top-k logprob overlap where tokens diverge) plus the 99% greedy-match target.
- Add **NFR-T6: one pinned benchmark client for all engines**; record client version in `environment.json`.
- Add **NFR-T7: fake-engine mode** to validate the load client at 100 concurrency.
- Add **NFR-T8: sampling correctness by statistical test** (chi-square, fixed seed), and stop-string-across-token-boundary tests.
- Add **NFR-P: cold-start breakdown** (load, allocate, warm-up, ready, first token).
- Add **NFR-P: memory compared at equal KV budget**, reported as max concurrent sequences at a given context.
- Add **goodput under SLO** as a headline metric next to raw throughput.
- Benchmark concurrency list: union of 1, 2, 4 … 128 and the brief's 1/10/50/100; headline runs 600 s.
- API (domain 9): `/v1/completions` must support `logprobs` (and prompt logprobs/echo for lm-eval loglikelihood tasks; exact lm-eval request shape **unverified**), SSE with a final `usage` chunk, a seed parameter, and a readiness endpoint. Without these the reused tools cannot run.
- Observability (domain 12): expose KV blocks used/free and queue depth so stress tests can check for leaks.
- CI: CPU suite on GitHub standard runners for Linux x64, Linux arm64 and Windows on every push (the repo is private today, per the project's CLAUDE.md, so this uses the account's free private-repo minute allowance, whose size is **not checked**; it becomes free and unlimited once public); GPU job on Modal, scheduled and on GPU-labelled PRs.

**Risks**
- Free T4 tiers: no BF16, quota unpublished, drivers may lag CUDA 13 (SGLang, newer vLLM wheels). Mitigation: rent an L4 for comparison runs.
- Client bottleneck at 100 concurrency on a 4–6 core box (Python clients). Mitigation: fake engine check; run client on a separate machine/cores.
- vLLM and SGLang change fast (vLLM 0.34 released a week ago); flags get renamed (SGLang's module moved from `sglang.bench_serving` to `sglang.benchmark.serving`). Mitigation: pin versions in a lock file per benchmark round.
- GPU nondeterminism makes equivalence tests flaky. Mitigation: logprob-closeness rules, fixed batch order in tests, quarantine policy (NFR-T3).
- Publishing a comparison that a competitor's maintainers dispute. Mitigation: defaults + tuned, raw files, configs, and invite reproduction.

**Open questions for the owner**
- The repo is private today. Make it public before heavy CI (free unlimited CPU runners), or stay within the private minute allowance?
- Monthly GPU budget for testing/benchmarking (this note assumes ≤ $10)?
- Which SLO to use for goodput on a T4 (proposal: TTFT ≤ 2 s, TPOT ≤ 100 ms)?
- Is a one-off TensorRT-LLM run worth ~$3 and a day of setup for the portfolio?
- Which small models are the fixed benchmark set (must be FP16-safe on T4 and have an official GGUF or convert cleanly)?

## Unverified items (to re-check)
- TensorRT-LLM 1.3's exact hardware list (the current page shows a Sept 2025 build); its licence field.
- SGLang 0.5.23 on Kaggle/Colab T4 drivers (CUDA 13 requirement).
- Kaggle GPU quota (≈ 30 h/week is from secondary sources).
- GitHub GPU runner hardware (T4?) and the $0.052 vs $0.07/min discrepancy.
- AIPerf metric formulas; vLLM `gpu_memory_utilization` default; MLPerf standard (non-interactive) 8B latency limits.
- Whether `vllm bench serve` can be installed without the full vLLM/PyTorch stack.
