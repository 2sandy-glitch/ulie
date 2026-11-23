# Context for Claude sessions

## What this is
Santhosh's from-scratch **LLM inference engine in C++**, started 23 Nov 2026:
- own GPU kernels in CUDA C++, compiled for AMD with HIP
- a CPU path everywhere
- one binary, no Python at run time

It's a learning and portfolio project towards a GenAI / AI engineer job (inference engineering).
Planning context and history live in his private ideas repo (`~/ideas`, project file
`projects/tinyserve.md`).

Read [README.md](README.md), then [docs/requirements.md](docs/requirements.md),
[docs/roadmap.md](docs/roadmap.md) and [docs/decisions.md](docs/decisions.md). Work one roadmap
version at a time.

## Current phase: research, then PRD (from 23 Nov 2026)
- The owner gave a research brief ([docs/research/brief.md](docs/research/brief.md)) with:
  - 15 domains
  - 5 engine teardowns (vLLM, SGLang, TensorRT-LLM, llama.cpp, ONNX Runtime)
  - a proposed architecture and phases
- **Work now:** fill the research notes ([docs/research/README.md](docs/research/README.md) has the tracker, the template and the suggested order). Then write the end-to-end PRD ([docs/prd/](docs/prd/README.md)).
- **No engine code** until the PRD is agreed.
- The brief disagrees with earlier decisions in places (language, own kernels, own tokenizer, CUDA-first, scope). These are listed as R1–R13 in research/README.md. Settle each one with evidence and record it in docs/decisions.md. Don't silently pick either side.
- The older drafts (requirements, platform-support, architecture, roadmap) are marked as drafts and get rewritten from the PRD.

## How he works
- He wants to **learn**: explain each concept simply first (with a short quiz), then tests, then
  code. C++ experience unknown: teach modern C++ (RAII, move semantics, light templates) as it
  comes up. Claude writes the code; **he reviews and approves every step**.
- Honest measurement only ([docs/benchmarking.md](docs/benchmarking.md)). Report misses and
  failures; never tune numbers to look good.
- Every version's write-up records **problems hit, decisions and trade-offs, what didn't work**.
- Plain English, short sentences, tables.

## His machine
- No GPU locally (6-core CPU, ~14 GB RAM).
- Part 1 of the roadmap (v0.1–v0.3: loader, tokenizer, CPU forward pass) runs entirely on it.
- GPU work runs on a rented GPU with SSH. Kaggle/Colab T4 is for quick checks (pick T4, not P100).

## Repo rules
- Private repo `2sandy-glitch/tinyserve`. **Commit and push only when he says so.**
- One commit per build step; plain, professional messages with a detailed body; **no
  Co-Authored-By or any AI attribution**.
- Repo-local git identity (already set). Never store his GitHub token anywhere; he points to his
  token file at push time.
- Never use or mention his employer's or past employers' code, products or data. Public models,
  public datasets, public papers only. Credit prior work.
- No CUDA/HIP headers outside `src/backends/` and `src/kernels/` (NFR-X6).
- Proven small libraries for plumbing (cpp-httplib, nlohmann/json, GoogleTest, CLI11, spdlog),
  pinned with FetchContent. Hand-written only where it's the learning goal.
