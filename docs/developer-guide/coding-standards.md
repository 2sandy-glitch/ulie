# Coding standards

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Short rules that keep the code readable and portable. Formatting and lint rules live in
`.clang-format` and `.clang-tidy`; this page explains the rules a tool cannot check. Ideas are
taken from the LLVM coding standards and the C++ Core Guidelines, adapted to a small project.

## 1. Language

| Rule | Why |
|---|---|
| C++20. No compiler extensions in host code | Builds on GCC, Clang, MSVC |
| CUDA C++ subset that also compiles with HIP | One kernel source for NVIDIA and AMD |
| No exceptions across a C ABI or out of a thread entry point | Clean failure; C callers cannot catch C++ exceptions |
| Exceptions allowed inside host code for start-up errors; hot paths use return values | Simple start-up code, predictable step loop |
| `-Wall -Wextra` (GCC/Clang), `/W4` (MSVC); warnings are errors in CI | Catch mistakes early |

## 2. Resources and ownership

- RAII for everything: memory, files, mmaps, streams, events, handles. No naked `new`/`delete`,
  no `malloc` in host code.
- One owner per resource. Use `std::unique_ptr` or a small RAII wrapper; `std::shared_ptr` only
  when sharing is real and documented.
- Non-owning views: `std::span`, `std::string_view`, ULIE's tensor view.
- Device memory is allocated at start-up or in pools; never inside the per-step loop.
- Objects read by more than one thread are immutable after start-up, or guarded and documented.

## 3. Errors

| Situation | How |
|---|---|
| User error (bad flag, bad model) | Clear message: what was found, what is needed, how to fix. Exit code from [running](../user-guide/running.md) |
| Recoverable runtime error | `ulie::Status` / `Result<T>` return value |
| Programmer error (broken invariant) | `ULIE_CHECK(cond, msg)`: logs and aborts in all builds |
| Every CUDA/HIP/BLAS call | Wrapped in a checking macro that turns the code into a ULIE error with file and line |

Never ignore a returned status. Never print a raw vendor error code to the user without context.

## 4. Naming and style

| Item | Style | Example |
|---|---|---|
| Types, classes | `PascalCase` | `BlockPool` |
| Functions, variables | `snake_case` | `allocate_blocks` |
| Constants | `kPascalCase` | `kMaxBlockSize` |
| Macros | `ULIE_UPPER_CASE` | `ULIE_CHECK` |
| Namespaces | `ulie::<module>` | `ulie::kv` |
| Member variables | trailing underscore | `free_list_` |

- Formatting: `clang-format` with the repo `.clang-format`. Do not hand-format.
- Headers use `#pragma once`. Include what you use.
- Functions short enough to read on one screen; files flagged for review above about 1,000 lines.
- Comments explain **why**, not what. Every non-obvious kernel has a comment with its memory access
  pattern and the reference it follows.

## 5. Portability rules (D31)

| Rule | Detail |
|---|---|
| Vendor isolation | CUDA, HIP, cuBLAS, hipBLAS headers and calls only in `src/backends/` and `src/kernels/`. The rest of the engine sees ULIE interfaces |
| One vendor header | A single `vendor.h` maps CUDA names to HIP names; kernels include only that |
| Warp size is a compile-time constant | `ULIE_WARP` is 32 or 64, chosen per target at compile time. Never read `warpSize` at run time in kernel logic |
| Lane masks are 64-bit on HIP | Use `lane_mask_t`; never assume 32 lanes in ballots or shuffles |
| No hard-coded device numbers | Shared memory, SM count, memory size come from capability detection |
| Every fast path has a fallback | Register it in the op registry with a supports() check ([adding a kernel](adding-a-kernel.md)) |
| Compile checks in CI | CUDA and HIP compile-only jobs with register and spill reports; a new spill is a review item |
| Host code is OS-neutral | OS calls (mmap, file, threads, signals) behind small wrappers in `core/` with Linux, Windows and macOS versions |

## 6. Dependencies

New dependencies need an RFC (D35). Allowed today: cpp-httplib, nlohmann/json, CLI11, spdlog,
GoogleTest, Hugging Face tokenizers (Rust), BLAS, cuBLAS/hipBLAS. All pinned by hash
([third_party/README.md](../../third_party/README.md)).

## 7. Reviews

- Core code (block pool, scheduler, kernels, sampler, engine loop) gets a line-by-line review and a
  short written "why" in the PR.
- Plumbing (CLI, config, logging, server glue) may be merged on green CI plus a skim.
- PRs stay under about 400 changed lines, not counting tests and golden files.
