# tools/quality/tasks/

**Owner:** Santhosh · **Status:** in progress · **Last updated:** 2026-12-29 · **Applies to:** v0.3.0

Task scores (T50, #58): does a quantised model still solve the problems that its original solves?
Python standard library only (3.10 or newer); the engine never uses it at run time.

## Use

```sh
# 1. On the machine with the model: one server, one file of answers. Repeat with the other weights.
python3 tools/quality/tasks/task_scores.py generate --url http://127.0.0.1:8000 --name bf16 \
    --output bf16.json --machine pc-2 --server-command "ulie serve --gpu-weight-dtype bf16, commit 1234567"

# 2. On any x86-64 Linux machine with Docker: is the sandbox closed, do the reference solutions pass?
python3 tools/quality/tasks/task_scores.py check

# 3. There: compare. The original comes first.
python3 tools/quality/tasks/task_scores.py score bf16.json int8.json --output scores.json
```

`generate` runs no answer and saves after each one, so the same command continues a stopped run. The
file holds the prompts, the request, the server's model card, the server command and the raw answers.
`score` needs no model. Files that were asked in different ways are refused.

| File | What it holds |
|---|---|
| `task_scores.py` | The three commands and the report |
| `problems.py` | Problem sets, prompts, answer readers, McNemar test |
| `sandbox.py`, `seccomp.json` | The container for generated code and its list of allowed system calls |

## Problems

Downloaded on first use into `~/.cache/ulie-task-scores` (`--data` changes it), and checked against
the pinned SHA-256 on every use. The repository holds no copy. URLs and hashes are in `problems.py`.

| Set | Source | Licence | Selection |
|---|---|---|---|
| `maths` | [GSM8K](https://github.com/openai/grade-school-math), test split | [MIT](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/LICENSE) | Lines 1, 34, 67, ...: every 33rd of 1,319, 40 problems |
| `code` | [HumanEval](https://github.com/openai/human-eval) | [MIT](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/LICENSE) | All 164 problems |

Both sets are old and public, so models may have seen them in training. That spoils a claim about how
good a model is, but not a comparison of the same model with two kinds of weights. The scores are not
comparable with published ones: the prompts and the selection differ.

## Asking and reading

Every problem is one user message in the model's chat template, with temperature 0, at most 1,024 new
tokens and `enable_thinking: false`. One question at a time is the default: with more, a GPU adds in
another order, and near-ties can then give other words.

| Set | How the answer is found | Unreadable |
|---|---|---|
| `maths` | The number after the last `Answer:`, compared by value. Markdown and LaTeX marks around it are ignored | No such line, no number or several numbers on it. A cut answer loses its unfinished last line first |
| `code` | The first fenced block that defines the function at the top level. It runs after the problem's own text (which holds imports and helpers), then the problem's tests run | No such block. Code without a fence is not guessed at |

An unreadable answer counts as not solved and has its own column. `cut` counts answers that ended at the
token limit; it overlaps the other columns.

## Reading the result

Both models get the same problems, so only the problems that exactly one of them solves say anything
about a difference. The tool reports both counts and the two-sided p of the exact
[McNemar test](https://doi.org/10.1007/BF02295996) on them.

**A difference of a few problems is no finding with sets of this size.** With fewer than 6 such
problems the test cannot give p < 0.05, even if all of them point the same way. The reverse also holds:
a high p does not prove that the models are equal. KL divergence and perplexity see much smaller
changes; these scores show whether a change matters for real answers.

## Running code written by a model

The code is treated as hostile. It runs only in a new Docker container per answer, and without Docker or
the pinned image `score` refuses the `code` set (`--sets maths` still works). The tool never pulls the
image; it prints the command. The image is used by digest, so a moved tag cannot change what runs.
Before the first answer a probe looks from inside the container whether every guard holds, because
Docker only warns when a host cannot enforce a limit. If one is missing, nothing runs.

| Guard | Stops |
|---|---|
| No network; no system call for sockets | Connections to the host, the network or the internet |
| Program sent through standard input, nothing mounted | Reading host files |
| Read-only files; 16 MiB `/tmp`; no shared memory, no message queues | Writing or filling the disk |
| User 65534, no capabilities, no new privileges | Using root rights |
| Own list of allowed system calls (`seccomp.json`), no new namespaces | Most of the kernel's attack surface |
| 64 processes, 256 MiB memory without swap, 1 CPU | Fork bombs, filling the memory |
| 10 s CPU time per process, 60 s in all, 1 MiB output | Endless loops, sleeping, endless printing |
| Core limit fixed at 1 | A crash that starts the host's crash handler, see below |

**Core dumps.** Many Linux hosts pipe core dumps to a program (`kernel.core_pattern` starts with `|`).
The kernel starts it as root on the host, also for a crash inside a container, and a core limit of 0 does
not prevent that. A limit of exactly 1 does
([`fs/coredump.c`](https://github.com/torvalds/linux/blob/v6.8/fs/coredump.c)), and `seccomp.json` keeps
the code from changing it.

**What this does not stop.** A container shares the kernel with the host, so a kernel bug could still let
code out; use a virtual machine for models you distrust. An answer that searches its own process for the
runner's secret mark could fake a pass, but not get out. Only Docker on x86-64 Linux with cgroup v2 was
tested. Elsewhere the probe is expected to refuse.

## Tests

`ctest -R 'tools\.task'`, or each file alone: `tests/tools/task_problems_test.py`,
`task_scores_test.py` and `task_sandbox_test.py`. The last one attacks the sandbox and is reported as
skipped without Docker and the image.
