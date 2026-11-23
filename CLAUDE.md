# Context for Claude sessions

## What this is
Santhosh's from-scratch **LLM inference engine for GPUs** (NVIDIA + AMD, own Triton kernels),
started 23 Nov 2026. It's a learning and portfolio project towards a GenAI / AI engineer job
(inference engineering). Planning context and history live in his private ideas repo
(`~/ideas`, project file `projects/tinyserve.md`).

Read [README.md](README.md), then [docs/requirements.md](docs/requirements.md) and
[docs/roadmap.md](docs/roadmap.md). Work one roadmap version at a time.

## How he works
- He wants to **learn**: explain each concept simply first (with a short quiz), then tests, then
  code. Claude writes the code; **he reviews and approves every step**.
- Honest measurement only ([docs/benchmarking.md](docs/benchmarking.md)). Report misses and
  failures; never tune numbers to look good.
- Every version's write-up records **problems hit, decisions and trade-offs, what didn't work**.
- Plain English, short sentences, tables.

## His machine
No GPU locally (6-core CPU, ~14 GB RAM). CPU runs the reference-path tests only. GPU work runs on
free Kaggle/Colab T4 (pick T4, not P100) or rented GPUs by the hour.

## Repo rules
- Private repo `2sandy-glitch/tinyserve`. **Commit and push only when he says so.**
- One commit per build step; plain, professional messages with a detailed body; **no
  Co-Authored-By or any AI attribution**.
- Repo-local git identity (already set). Never store his GitHub token anywhere; he points to his
  token file at push time.
- Never use or mention his employer's or past employers' code, products or data. Public models,
  public datasets, public papers only. Credit prior work.
- No vendor-specific code outside `tinyserve/backends/` (NFR-X5).
