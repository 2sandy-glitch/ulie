# Building ULIE

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-29 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

How to build ULIE from source on Linux, macOS and Windows. This page describes the build as it
is after tasks T01 and T02 ([plan/tasks.md](../plan/tasks.md)): CMake presets, a Makefile, a
developer Docker image, a CI workflow and pinned third-party libraries. The build produces the
`ulie` program (`--version`, `--help`), the `ulie::core` library, one CUDA/HIP stub file and
GoogleTest unit tests.

## 1. Overview

| Item | Choice | Source |
|---|---|---|
| Language | C++20 (host), CUDA C++ for kernels, compiled for AMD with HIP | ADR-0003, ADR-0007 |
| Build system | CMake with `CMakePresets.json`, Ninja generator | [ADR-0018](../adr/0018-build-and-dependencies.md) |
| CMake | 3.28 minimum, 4.x recommended | T01 |
| Build output | `build/<preset>/` (ignored by git) | T01 |
| Shortcuts | `Makefile` on Linux and macOS | T01 |
| Pinned toolchain | Developer image [docker/Dockerfile.build](../../docker/Dockerfile.build) | T01 |
| C++ dependencies | FetchContent, pinned by release archive hash (from T02) | ADR-0018, [third_party/README.md](../../third_party/README.md) |
| Rust (build time only) | cargo builds the tokenizer shim; crates pinned by `Cargo.lock` (from T09) | ADR-0006, section 9a |

## 2. Quick start

### Linux

Needs: GCC 13+ or Clang 17+, CMake 3.28+ (4.x recommended), Ninja, git, and the Rust toolchain
(cargo, section 9a). The first configure and build need internet access to download the pinned
libraries and crates (sections 9 and 9a).

```sh
make test                 # configure + build + ctest with the cpu preset
./build/cpu/apps/ulie/ulie --version   # prints: ulie 0.1.0
```

Without make:

```sh
cmake --preset cpu && cmake --build --preset cpu && ctest --preset cpu
```

No local toolchain? Use the developer image: `make build-image` once, then `make test IN_DOCKER=1`
(section 5).

### macOS (Apple silicon, x86-64)

Needs: Apple Clang from Xcode 15 or newer (`xcode-select --install`), CMake and Ninja
(`brew install cmake ninja`), and Rust from [rustup.rs](https://rustup.rs). Same commands as Linux. macOS has the CPU backend only.

### Windows (x64, ARM64)

Needs: Visual Studio 2022 17.10 or newer with the "Desktop development with C++" workload. It
ships CMake and Ninja; check `cmake --version` is 3.28 or newer. Also install Rust with
`rustup-init.exe` from [rustup.rs](https://rustup.rs) (the default MSVC host toolchain).

1. Open "Developer PowerShell for VS 2022" (x64), or the "ARM64 Native Tools Command Prompt" on
   ARM64. The presets use Ninja, so the compiler must come from this shell.
2. Run the preset commands. The Makefile is not used on Windows.

```powershell
cmake --preset cpu
cmake --build --preset cpu
ctest --preset cpu
.\build\cpu\apps\ulie\ulie.exe --version
```

Clone to a short path (for example `C:\src\ulie`) to avoid long-path build errors. `cpu-asan`
and `cpu-tsan` are not supported with MSVC.

## 3. Presets

Each preset has a configure, a build and a test preset with the same name. Output goes to
`build/<preset>`.

| Preset | Build type | Backend | What it is for | OS |
|---|---|---|---|---|
| `cpu` | Release | CPU | Normal build and tests | Linux, macOS, Windows |
| `cpu-debug` | Debug | CPU | Debugging, assertions on | Linux, macOS, Windows |
| `cpu-asan` | Debug | CPU | AddressSanitizer + UndefinedBehaviorSanitizer | Linux, macOS (not MSVC) |
| `cpu-tsan` | Debug | CPU | ThreadSanitizer | Linux, macOS (not MSVC) |
| `cuda` | Release | CPU + CUDA | Adds `ulie::backend_cuda` | Linux, Windows |
| `hip` | Release | CPU + HIP | Adds `ulie::backend_hip` | Linux |

```sh
cmake --preset cpu-debug
cmake --build --preset cpu-debug
ctest --preset cpu-debug
```

## 4. Build options

| Option | Default | Meaning |
|---|---|---|
| `ULIE_BACKEND_CUDA` | OFF (ON in `cuda`) | Build the CUDA backend |
| `ULIE_BACKEND_HIP` | OFF (ON in `hip`) | Build the HIP backend |
| `ULIE_BUILD_TESTS` | ON | Build the tests run by `ctest` |
| `ULIE_WERROR` | OFF (ON in CI) | Treat compiler warnings as errors |
| `ULIE_SANITIZE` | empty | Sanitizer list: `address;undefined` (set by `cpu-asan`) or `thread` (set by `cpu-tsan`). GCC and Clang only |
| `ULIE_BUILD_FUZZERS` | OFF | Build the libFuzzer targets in `tests/fuzz/` (Clang only). Adds `-fsanitize=fuzzer-no-link,address,undefined` to every target; leave `ULIE_SANITIZE` empty. Example: `cmake -S . -B build/fuzz -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DULIE_BUILD_FUZZERS=ON -DULIE_BUILD_TESTS=OFF`, then `build/fuzz/tests/fuzz/safetensors_fuzz <scratch dir> tests/fuzz/corpus/safetensors -max_total_time=60` (new inputs go to the scratch dir, not the repo) |
| `ULIE_GPU_RESOURCE_REMARKS` | OFF | Print each GPU kernel's registers, spills and shared memory while compiling (`-Xptxas=-v` for CUDA, `-Rpass-analysis=kernel-resource-usage` for HIP); the input of the resource report (T26) |
| `ULIE_USE_BLAS` | ON | Use a BLAS library for the CPU GEMM when one is found (T10). Not found, or OFF: the built-in blocked C++ GEMM is used. Never a configure error |
| `ULIE_GGUF_RUST` | OFF | Parse GGUF headers with the safe-Rust parser (`src/loader/gguf/rust/`, RFC-0004) instead of the C++ one. Both are always built for the tests and the `gguf_diff_fuzz` target; the default flips to ON once the checks of issue #151 have passed ([state](../design/modules/loader.md#as-built-gguf-reader-t41)) |

Set an option on top of a preset:

```sh
cmake --preset cpu -DULIE_WERROR=ON
```

### 4.1 BLAS for the CPU GEMM (T10)

The CPU GEMM op calls `cblas_sgemm` from a BLAS library when the build finds one, and the plain
blocked C++ GEMM (`gemm_blocked`) otherwise. Both give the same results within the GEMM test
tolerance. The configure step prints which one it chose (`ULIE: BLAS for GEMM: ...` or `no BLAS
with cblas_sgemm found`), and `ulie` logs it at start-up (`"msg":"cpu features"`, field `blas`).

How the build looks: CMake's `FindBLAS` tries OpenBLAS, then Apple Accelerate, then any BLAS it
can find (`-DBLA_VENDOR=<name>` picks one). A library is used only if it links `cblas_sgemm`; the
reference netlib `libblas` has no CBLAS functions and is skipped. No BLAS header is needed: ULIE
declares the one function it calls. ThreadSanitizer builds (`cpu-tsan`) never use BLAS, because
ThreadSanitizer cannot see how OpenBLAS threads synchronise and reports false races.

| OS | Install | Notes |
|---|---|---|
| Ubuntu / Debian | `sudo apt-get install libopenblas-dev` | The runtime package alone (`libopenblas0`) is not enough: CMake needs the `libopenblas.so` link from the `-dev` package. CI and the developer image install it |
| Fedora | `sudo dnf install openblas-devel` | |
| Arch | `sudo pacman -S openblas` | |
| macOS | nothing | Accelerate ships with macOS; `brew install openblas` also works (`-DBLA_VENDOR=OpenBLAS -DCMAKE_PREFIX_PATH=$(brew --prefix openblas)`) |
| Windows | optional | No BLAS by default; the blocked GEMM is used. With vcpkg: `vcpkg install openblas`, then configure with the vcpkg toolchain file |

Without root, point CMake at an existing `libopenblas.so.0` with a folder that holds a
`libopenblas.so` symlink: `-DCMAKE_LIBRARY_PATH=<that folder>`.

## 5. Makefile (Linux and macOS)

The Makefile wraps the presets. `make` with no target prints the help.

| Command | What it does |
|---|---|
| `make help` | List the targets (default) |
| `make configure` | `cmake --preset $(PRESET)` |
| `make build` | Configure if needed, then build |
| `make test` | Build, then `ctest` |
| `make format` | Run clang-format in place on tracked and new C++/CUDA files (`spikes/` opts out) |
| `make format-check` | Fail if any of those files is not clang-format clean |
| `make rust-lint` | `cargo fmt --check` and `cargo clippy -D warnings` on every Rust crate (section 9a) |
| `make fuzz-rust` | `cargo fuzz` on the Rust GGUF parser for `FUZZ_SECONDS` (default 60); needs a nightly toolchain (section 9b) |
| `make asan` | Build and test with the `cpu-asan` preset |
| `make tsan` | Build and test with the `cpu-tsan` preset |
| `make guards` | Vendor-isolation (D31) and golden-lock (D27) checks; host only, needs bash and git (T05) |
| `make hooks` | Copy `scripts/hooks/pre-commit` into `.git/hooks/` (T05; does not change git config) |
| `make clean` | Remove the whole `build/` folder |
| `make build-image` | Build the developer image `ulie-build:local` |

| Variable | Default | Meaning |
|---|---|---|
| `PRESET` | `cpu` | Preset to use, for example `make build PRESET=cpu-debug` |
| `JOBS` | number of CPUs | Parallel build jobs |
| `IN_DOCKER` | `0` | `IN_DOCKER=1` runs the target inside `ulie-build:local` |
| `CMAKE_ARGS` | empty | Extra configure options, for example `CMAKE_ARGS='-DULIE_WERROR=ON'` |

The Makefile builds in `build/<preset>`, or `build/docker-<preset>` with `IN_DOCKER=1`, because
one CMake cache cannot serve both the host and the image compilers.

### Building in Docker

[docker/Dockerfile.build](../../docker/Dockerfile.build) is a CPU-only toolchain image: Ubuntu
24.04 (pinned by digest), GCC 14, Clang/clang-format/clang-tidy 21, CMake 4.2.3, Ninja, ccache.
Details: [docker/README.md](../../docker/README.md).

```sh
make build-image          # once, or after Dockerfile.build changes
make test IN_DOCKER=1     # repo mounted at /work, built as your uid, output in build/docker-cpu
make format-check IN_DOCKER=1
```

The image has no CUDA or ROCm. `make build PRESET=cuda IN_DOCKER=1` does not work; see section 6.

## 6. GPU backends (compile-only)

No GPU is needed to compile the `cuda` and `hip` presets. A GPU is needed only to run GPU tests.
At T01 the GPU code is one stub, `src/backends/cuda/gpu_stub.cu`. It is compiled as CUDA for
`ulie::backend_cuda` and as HIP for `ulie::backend_hip`, so both toolchains are checked from one
source (D31).

### CUDA (NVIDIA)

| Need | Value |
|---|---|
| CUDA toolkit | 12.8 or newer for the full default list (sm_100 and sm_120 need 12.8) |
| OS | Linux, Windows |
| Default architectures | `75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual` |

The last entry adds PTX for sm_120, so newer GPUs can JIT-compile it. With an older toolkit,
architectures it does not support are dropped and CMake prints a message.

### HIP (AMD ROCm)

| Need | Value |
|---|---|
| ROCm | A release that supports the target list (gfx1151 needs a recent ROCm) |
| OS | Linux |
| Default architectures | `gfx90a;gfx942;gfx1030;gfx1100;gfx1151` |

### Faster local GPU builds

Build only for your own GPU:

```sh
cmake --preset cuda -DCMAKE_CUDA_ARCHITECTURES=86-real   # RTX A4000 / RTX 3050 (Ampere)
cmake --preset hip  -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build --preset cuda
```

With the Makefile: `make build PRESET=cuda` (uses the default list; needs the toolkit installed).

### Kernel resource report (T26)

`make gpu-report GPU_PRESET=cuda` (or `hip`) rebuilds the GPU backend in
`build/gpu-report-<preset>/` with `ULIE_GPU_RESOURCE_REMARKS=ON` and runs
`scripts/gpu_resource_report.py`. It writes `gpu-resources.json` and `gpu-resources.md`: for each
kernel and target, registers, spill bytes, shared memory and theoretical occupancy (CUDA:
computed from the CUDA guide's per-SM limits and the launch block sizes in
`scripts/gpu_block_sizes.json`; HIP: waves per SIMD as printed by the compiler). It exits 1 and
names the kernel when a kernel spills more than `cmake/gpu_resource_limits.json` allows (default
0 bytes; a raise needs a reason in the commit). Update `scripts/gpu_block_sizes.json` when a
launch changes block size.

### In CI

CI compiles the `cuda` preset in an official NVIDIA CUDA devel container and the `hip` preset in
an official ROCm dev container. Both are compile-only, build the full default target lists, and
run the resource report: its table goes to the job summary, the files are kept as the
`gpu-resources-cuda` and `gpu-resources-hip` artifacts, and a spill over the limit fails the job. The image tags are pinned in
`.github/workflows/ci.yml` (at T01: `nvidia/cuda:13.5.0-devel-ubuntu24.04` and
`rocm/dev-ubuntu-24.04:7.2.4`). Without a local toolkit, push the branch and ask Santhosh for the
`run-ci` label ([workflow.md](workflow.md#5-ci-only-when-it-matters)).

## 7. CI (D36)

CI does not run on every push. The workflow `.github/workflows/ci.yml` runs:

| Trigger | Jobs |
|---|---|
| Pull request with the `run-ci` label | Linux jobs |
| Pull request with the `run-ci-full` label | Linux jobs + Windows x64 |
| Manual run (**Run workflow**) | Linux jobs; input `full=true` adds Windows x64 |
| Tag `v*` | Linux jobs + Windows x64 |

| Job | What it checks |
|---|---|
| lint | clang-format diff; `make rust-lint` (rustfmt and clippy on every Rust crate; added 2026-12-29, not yet run in CI) |
| guards | `scripts/check_vendor_isolation.sh` (no CUDA/HIP outside `src/backends/`, D31); on pull requests also `scripts/check_golden_lock.sh` (no change under `tests/golden/` without the `golden-approved` label, D27) |
| CPU Linux x64 | GCC and Clang, `-DULIE_WERROR=ON`, build and `ctest` |
| Sanitizers | `cpu-asan` (ASan + UBSan) and `cpu-tsan`; any report fails the test (`halt_on_error=1`, `-fno-sanitize-recover=all`) |
| Windows x64 | MSVC, build and `ctest` (full runs only) |
| macOS, Linux arm64, Windows arm64 | **Off for now** (Santhosh, 2026-11-30: focus on Linux and Windows). Turn on later with repository variables `ULIE_MACOS_RUNNERS=true` and `ULIE_ARM_RUNNERS=true` |
| CUDA | Compile-only in the NVIDIA CUDA devel container |
| HIP | Compile-only in the ROCm dev container |

## 8. Tool versions

Each row is filled with the date and machine when the build is verified there.

| Machine | Compiler | CMake | Ninja | Verified |
|---|---|---|---|---|
| Linux laptop (Ubuntu 26.04, x86-64) | GCC 15.2, Clang 21.1.8 | 4.2.3 | 1.13.2 | 2026-11-30 (T02): `make test` with GCC and Clang and `-DULIE_WERROR=ON`, `make asan`, `make tsan`, `make format-check` pass. Clang on this laptop needs `-DCMAKE_CXX_FLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15` |
| Developer image `ulie-build:local` | GCC 14.2, Clang 21.1.8 | 4.2.3 | 1.11.1 | 2026-11-30 on the Linux laptop: `make test`, `make asan`, `make format-check` with `IN_DOCKER=1` pass |
| Linux arm64 (CI) | to be verified in CI | | | |
| Windows x64 / arm64 (CI) | to be verified in CI | | | |
| macOS (CI) | to be verified in CI | | | |
| CUDA container (CI) | to be verified in CI | | | |
| ROCm container (CI) | to be verified in CI | | | |

clang-format output can change between major versions. The laptop, the developer image and CI
all use clang-format 21.1.8 (CI installs the pinned PyPI wheel). Change all three together.

## 9. Dependencies and offline builds

[cmake/UlieDependencies.cmake](../../cmake/UlieDependencies.cmake) fetches GoogleTest, CLI11,
nlohmann/json and cpp-httplib with FetchContent. Each is pinned to a release archive by SHA-256.
Versions and licences: [third_party/README.md](../../third_party/README.md).

| Item | Behaviour |
|---|---|
| First configure | Downloads the archives into `build/<preset>/_deps` (about 3.5 MB). Needs internet |
| Later configures | Reuse `_deps`; nothing is downloaded again. `make clean` removes it |
| Hash mismatch | Configure stops with an error; the archive is never used |
| GoogleTest | Fetched only when `ULIE_BUILD_TESTS=ON` |
| Warnings | Dependencies are `SYSTEM`: they get no ULIE warning flags and no `-Werror` |

Offline or cached builds: point `FETCHCONTENT_BASE_DIR` at a folder that an online configure
has already filled, and turn on `FETCHCONTENT_FULLY_DISCONNECTED` so CMake never tries the network.

```sh
# Once, online: fill a shared cache.
cmake --preset cpu -DFETCHCONTENT_BASE_DIR=$HOME/.cache/ulie-deps
# Later, offline, any preset:
cmake --preset cpu-debug -DFETCHCONTENT_BASE_DIR=$HOME/.cache/ulie-deps \
      -DFETCHCONTENT_FULLY_DISCONNECTED=ON
```

The Makefile passes the same options with `CMAKE_ARGS`:

```sh
make test CMAKE_ARGS="-DFETCHCONTENT_BASE_DIR=$HOME/.cache/ulie-deps -DFETCHCONTENT_FULLY_DISCONNECTED=ON"
```

## 9a. Rust toolchain (tokenizer shim, T09)

The tokenizer is Hugging Face `tokenizers` (Rust) behind a small C shim in
`src/tokenizer/shim/` ([ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md)). Rust is
needed at build time only; the `ulie` binary links the shim statically.

| Item | Value |
|---|---|
| Toolchain | Rust stable, minimal profile. Tested: 1.100.1 on the laptop (full build and tests) and in the developer image (`cargo build` and `cargo test` of the shim); CI pins the same version (`RUST_TOOLCHAIN` in ci.yml), not yet run in CI. The crates declare 1.85 as their minimum; older than 1.100.1 is untested |
| Install (Linux, macOS) | `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \| sh -s -- -y --profile minimal` (installs into `~/.rustup` and `~/.cargo` for your user) |
| Install (Windows) | `rustup-init.exe` from [rustup.rs](https://rustup.rs), MSVC host |
| How CMake finds it | `cargo` on `PATH`, `$CARGO_HOME/bin`, `~/.cargo/bin`; or `-DULIE_CARGO=/path/to/cargo`. Without it, configure stops with these install steps |
| Build | `cargo build --release --locked` into `build/<preset>/cargo/` (custom command in [cmake/UlieTokShim.cmake](../../cmake/UlieTokShim.cmake)); the static library is the IMPORTED target `ulie::tok_shim` |
| Crates | Pinned by the committed `src/tokenizer/shim/Cargo.lock`; `--locked` fails if it would change. No C or C++ code in the crate graph |
| Download | The first build downloads about 90 crates into `~/.cargo/registry` |
| Offline | Run `cargo fetch --locked --manifest-path src/tokenizer/shim/Cargo.toml` once online, then set `CARGO_NET_OFFLINE=true` for configure and build (CMake then adds `--offline`) |
| Sanitizers | The Rust code is not instrumented; ASan, UBSan and TSan builds link it as is and pass (2026-12-01, laptop) |

Rust unit tests of the shim (Python-style `tojson` floats, `strftime`, `{% generation %}`
rewrite), not run in CI yet:

```sh
cd src/tokenizer/shim
cargo test --release --locked --target-dir ../../../build/cpu/cargo
```

Format and lints of all three crates (the shim, the GGUF parser `src/loader/gguf/rust/` and its fuzz
target): `make rust-lint`, also a step of CI's lint job. `rustfmt.toml` uses the same 100 columns as
`.clang-format`; `rustfmt` and `clippy` need `rustup component add rustfmt clippy` on a minimal
install.

## 9b. Fuzzing the Rust GGUF parser (cargo fuzz, #151)

libFuzzer sees no coverage inside Rust code from a normal build, so the safe-Rust GGUF parser
(RFC-0004) also has a target of its own, `src/loader/gguf/rust/fuzz/`. It is a development tool: a
separate Cargo workspace that no ULIE build uses. It needs a C++ compiler,
[cargo-fuzz](https://rust-fuzz.github.io/book/cargo-fuzz.html) and a nightly toolchain, which the
Makefile pins by date (`RUST_FUZZ_TOOLCHAIN`):

```sh
rustup toolchain install nightly-2026-12-20 --profile minimal
cargo install cargo-fuzz --version 0.13.2 --locked
make fuzz-rust FUZZ_SECONDS=3600      # new inputs and crashes go to build/fuzz-rust/
```

To keep both out of your normal Rust installation, set `RUSTUP_HOME` and `CARGO_HOME` to a folder of
their own for these three commands. The other fuzz targets need only Clang: `make fuzz`,
[tests/fuzz/README.md](../../tests/fuzz/README.md).

## 10. Later tasks

| Topic | Task |
|---|---|
| BLAS selection | With the CPU backend task |
| The Rust tokenizer shim | With the tokenizer task |
