# docker/

**Owner:** Santhosh · **Status:** developer image accepted (T01); runtime images in review (ST5) · **Last updated:** 2026-12-26 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

Container images for ULIE: one Dockerfile per variant.

| File | Image | Status |
|---|---|---|
| `Dockerfile.build` | Developer CPU toolchain for `make ... IN_DOCKER=1` | Available (T01) |
| `Dockerfile.cpu` | CPU server, `ulie:cpu` | In review (ST5) |
| `Dockerfile.cuda` | NVIDIA server, `ulie:cuda` | In review (ST5) |
| `Dockerfile.rocm` | AMD server, `ulie:rocm` | In review (ST5), build only: no AMD card to run it |
| `compose.yaml` | The three servers as profiles, port on 127.0.0.1 | In review (ST5) |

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

## Runtime images (ST5)

```sh
make images IMAGES=cpu                       # or cuda, rocm; no IMAGES: all three
docker run --rm -p 127.0.0.1:8000:8000 -v /path/to/model:/models:ro ulie:cpu
docker run --rm -p 127.0.0.1:8000:8000 -v /path/to/model:/models:ro --gpus all ulie:cuda
MODEL_DIR=/path/to/model docker compose -f docker/compose.yaml --profile cpu up --build
```

| Point | Detail |
|---|---|
| User | uid and gid 10001, no login. The model folder must be readable by it |
| Weights | None inside; mount a model folder read-only at `/models`. A Hugging Face snapshot folder holds links into its cache: mount the whole cache and set `ULIE_MODEL` to the snapshot path |
| Settings | Every `ULIE_*` variable ([configuration](../docs/user-guide/configuration.md)), or flags after the image name: `ulie:cpu serve --max-num-seqs 8` |
| Exposure | The server listens on every address inside the container, so publish the port on `127.0.0.1` or set `ULIE_API_KEY` |
| Health | `HEALTHCHECK` asks `/ready`; 10 minutes of start period for loading. Move the port with `ULIE_PORT`, not `--port`, or the check asks the wrong one |
| Stop | `docker stop -t 40`: running answers get up to `drain-timeout-s` (30 s) |
| GPU, NVIDIA | `--gpus all` needs the NVIDIA Container Toolkit on the host. cuBLAS is in the image |
| GPU, NVIDIA under WSL 2 | Works without the toolkit (tested on the RTX A4000): `--device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro -e LD_LIBRARY_PATH=/usr/lib/wsl/lib` |
| GPU, AMD | `--device /dev/kfd --device /dev/dri` and the host's `video` and `render` groups. No hipBLAS in the image: ULIE's own GEMM runs |

`docker/test_image.sh IMAGE [MODEL_DIR]` (`make image-test`) checks an image: non-root, no weights,
libraries, `doctor`, health check, `scripts/smoke_test.sh`, the official `openai` SDK test, clean stop.
Base images are pinned by digest. Nothing is published to a registry yet.

Plan: part of v0.2 in [scope.md](../docs/plan/scope.md) (D37).
