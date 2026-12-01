# docker/

**Owner:** Santhosh · **Status:** developer image accepted (T01); runtime images planned (v0.2, December) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

Container images for ULIE: one Dockerfile per variant.

| File | Image | Status |
|---|---|---|
| `Dockerfile.build` | Developer CPU toolchain for `make ... IN_DOCKER=1` | Available (T01) |
| `Dockerfile.cpu` | CPU build, any x86-64 or arm64 host | Planned (v0.2, ST5) |
| `Dockerfile.cuda` | NVIDIA build (CUDA runtime) | Planned (v0.2, ST5) |
| `Dockerfile.rocm` | AMD build (ROCm runtime) | Planned (v0.2, ST5) |

## Developer image (`Dockerfile.build`)

A pinned Linux toolchain, so a build in Docker matches CI and other machines. It holds tools
only. The repo is mounted at `/work`; nothing is copied into the image.

| Tool | Version | Source |
|---|---|---|
| Base | Ubuntu 24.04 (noble) | Docker Hub, pinned by digest |
| GCC | 14 (default `gcc`, `g++`, `cc`, `c++`) | noble packages |
| Clang, clang-format, clang-tidy, lld | 21 | apt.llvm.org (key fingerprint checked) |
| CMake | 4.2.3 | Kitware release, SHA-256 checked |
| Ninja, git, python3, ccache | noble versions | noble packages |
| Rust (cargo, rustc), minimal profile | 1.100.1, through rustup-init 1.29.3 | static.rust-lang.org, SHA-256 checked (T09 tokenizer shim) |

No CUDA or ROCm. GPU compile checks use the official NVIDIA CUDA devel and ROCm dev images
([building.md](../docs/developer-guide/building.md#6-gpu-backends-compile-only)).

Build the image once (from the repo root):

```sh
make build-image
# same as: docker build -f docker/Dockerfile.build -t ulie-build:local .
```

Use it through the Makefile:

```sh
make test IN_DOCKER=1
make asan IN_DOCKER=1
make format-check IN_DOCKER=1
```

Or directly:

```sh
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/work" ulie-build:local cmake --version
```

| Build argument | Default | Meaning |
|---|---|---|
| `USER_UID` / `USER_GID` | 1000 / 1000 | uid and gid of the `dev` user; set to your own if they differ |
| `LLVM_VERSION` | 21 | Clang tools major version |
| `GCC_VERSION` | 14 | GCC major version |
| `CMAKE_VERSION` | 4.2.3 | Change together with the two `CMAKE_SHA256_*` arguments |

The ccache directory is `/tmp/ccache` inside the container, so it is lost with `--rm`. Mount a
host directory there to keep it.

## Rules for the runtime images (v0.2)

Multi-stage builds, non-root user, no model weights inside the image (mount them read-only),
base images pinned by digest, health and readiness probes on `/health` and `/ready`.

Plan: part of v0.2 in [scope.md](../docs/plan/scope.md) (D37).
