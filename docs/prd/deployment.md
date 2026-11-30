# 15. Deployment and packaging

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:** [deployment-and-environments](../research/domains/deployment-and-environments.md), [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md), [security-and-supply-chain](../research/domains/security-and-supply-chain.md), [reliability](../research/domains/reliability.md), [recommended-stack](../research/recommended-stack.md) §12, [feasibility](../research/feasibility.md); [D18](../decisions.md), [D19](../decisions.md), [D21](../decisions.md); [ADR-0013](../adr/0013-configuration-flags-env-yaml.md), [ADR-0014](../adr/0014-deployment-and-hosting.md), [ADR-0018](../adr/0018-build-and-dependencies.md), [ADR-0008](../adr/0008-platform-support-tiers.md); [nfr.md §6](../nfr.md#6-scalability-limits-and-portability)

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md). Docker images are stretch for v0.1.0 ([plan/scope.md](../plan/scope.md)).

## 15.1 What this section is

This section says **what we ship, how a user installs and configures it, and where it is hosted**.
It serves goal G-03, "environment agnostic" ([section 2](goals-and-non-goals.md)), and use cases
UC-10, UC-11, UC-12 and UC-19 ([section 3](users-and-use-cases.md)).

| Topic | Owned here | Owned elsewhere (linked, never restated) |
|---|---|---|
| Build from source, presets, offline build | DP-01 to DP-07 | Dependency pinning: NFR-S25. Toolchain versions: NFR-SC33 to NFR-SC35 |
| Release archives (tar.gz / zip) | DP-08 to DP-17 | CPU variant dispatch: NFR-SC31. CUDA 12/13 pair: NFR-SC34. SBOM: NFR-S28. Attestations: NFR-S29 |
| Install without admin, offline use | DP-18 to DP-22 | Model naming and hashes: NFR-S09, NFR-S10 |
| Docker images | DP-23 to DP-37 | Non-root and no weights in images: NFR-S30. Restart policy example: NFR-R24 |
| Kubernetes example | DP-38 to DP-44 | Probes: NFR-M09 to NFR-M11. Drain: NFR-R30. Replicas: NFR-SC23 to NFR-SC25 |
| Configuration | DP-45 to DP-56 | Secrets (only from env or files): NFR-S24. Effective-config log line: NFR-LG20. Deprecation warnings: NFR-LG22 |
| Hosting and release flow | DP-57 to DP-63 | Vulnerability scans: NFR-S27 |
| Licences, notices and reproducible builds | DP-64 to DP-70 | Licence policy and its reasons: [section 16](licensing-and-maintenance.md). SBOM: NFR-S28 |
| Platform tiers, start-up compatibility checks | None | [Section 6](backends-and-compatibility.md), NFR-SC26 to NFR-SC32, NFR-R13 |
| CLI commands and flags (`serve`, `generate`, `info`, ...) | None | FR-A, [section 9](api.md) |

**ID prefix.** This section owns the `DP` prefix (deployment, packaging, configuration, release), numbered DP-01 upwards and listed in [README](README.md#ids-the-prd-owns).

**In short**
- **One native binary, `ulie`, with no Python at run time** ([D9](../decisions.md)). A native binary is a few hundred MB with its GPU libraries; Python serving images are 7-15 GB ([deployment-and-environments](../research/domains/deployment-and-environments.md) F5, R1; the binary size is an estimate).
- **Three ways to install:** build from source, unpack a tar.gz / zip, or `docker run`. No installer, no admin rights except for the GPU driver.
- **Docker comes first, not last.** CPU and CUDA images are Must at M3; a ROCm image comes with the AMD run at M5 ([D19](../decisions.md), [ADR-0014](../adr/0014-deployment-and-hosting.md)).
- **Kubernetes is an example, not a product.** One Deployment + Service + probes, tested on kind with the CPU image. No Helm chart, operator or DRA (NG-21).
- **Configuration has one schema and three inputs:** flags, `ULIE_*` env vars and an optional YAML file. CLI > env > file > defaults. Unknown keys are errors ([D18](../decisions.md), [ADR-0013](../adr/0013-configuration-flags-env-yaml.md)).
- **Hosting is one GitHub account:** code, CPU CI, releases and images on `ghcr.io`. GPU tests run on Kaggle, RunPod / Vast.ai and Modal ([ADR-0014](../adr/0014-deployment-and-hosting.md)).

## 15.2 What we ship

| Artefact | Who it is for | Backends | Platforms | Priority | First milestone | Source |
|---|---|---|---|---|---|---|
| Source + CMake presets | Developers, reviewers, unsupported platforms | CPU, CUDA, HIP | Every Tier 1 and Tier 2 platform | Must | M1 | [ADR-0018](../adr/0018-build-and-dependencies.md) |
| Release archive (tar.gz on Linux and macOS, zip on Windows) | Laptops, servers without Docker, air-gapped hosts | One archive per backend; CUDA as a 13.x archive (plus 12.x if NFR-SC34 triggers) | Linux x86-64 CPU and CUDA (M3); Windows x64 CPU (M3); Linux arm64, macOS arm64 CPU, Windows x64 CUDA, Linux ROCm (M5) | Must (Tier 1); Should (Tier 2) | M3 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F7, F8; [recommended-stack](../research/recommended-stack.md) §12 |
| Docker image, CPU | Docker hosts, Kubernetes, CI | CPU | linux/amd64 | Must | M3 | [D19](../decisions.md) |
| Docker image, CUDA | GPU servers, rented pods | CUDA | linux/amd64 | Must | M3 | [D19](../decisions.md) |
| Docker image, ROCm | AMD Instinct servers | HIP / ROCm | linux/amd64 | Should | M5 | [D19](../decisions.md), [ADR-0014](../adr/0014-deployment-and-hosting.md) |
| Kubernetes example manifest | Cluster operators | CPU image (tested); GPU variant documented | kind (tested) | Should | M5 | [ADR-0014](../adr/0014-deployment-and-hosting.md), [feasibility](../research/feasibility.md) |
| systemd unit, Docker restart policy, K8s probe examples | Operators on single hosts | All | Linux | Must (owned by NFR-R24) | M3 | [reliability](../research/domains/reliability.md) |
| Monitoring compose file (ULIE + Prometheus + Grafana) | Operators | All | Docker hosts | Owned by NFR-M20 | M3 | [observability](../research/domains/observability.md) |

The `deploy/` folder holds the Dockerfiles, the Kubernetes example, the systemd unit and the
monitoring compose file ([architecture.md](../design-history/architecture.md), repo layout).

## 15.3 Build from source

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| DP-01 | ULIE builds from a fresh clone with two commands per platform: `cmake --preset <name>` and `cmake --build --preset <name>`. The build uses CMake 4.x with `CMakePresets.json` | Must | Fresh-clone CI job on every Tier 1 and Tier 2 CPU runner (UC-19) | M1 | [ADR-0018](../adr/0018-build-and-dependencies.md); [deployment-and-environments](../research/domains/deployment-and-environments.md) F7 |
| DP-02 | Presets exist for: CPU release, CPU debug, sanitizer (ASan/UBSan), CUDA release, ROCm compile-only check. Each preset name says its backend and build type | Must (CPU, debug, sanitizer, CUDA); Must (ROCm compile-only from M2) | CI runs each preset. A test lists the presets and fails if one is missing | M1 (CPU), M2 (CUDA, ROCm) | [ADR-0018](../adr/0018-build-and-dependencies.md); [D12](../decisions.md) |
| DP-03 | The CPU preset needs no GPU toolkit. The CUDA and ROCm presets find the vendor toolkit on the system; they never download it | Must | CPU CI runners have no CUDA installed and still pass. Code review of the CMake files | M1 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F7 |
| DP-04 | The build works offline from a pre-fetched dependency cache with `FETCHCONTENT_FULLY_DISCONNECTED=ON` | Must | CI job: fetch once, cut the network, build again | M1 | [ADR-0018](../adr/0018-build-and-dependencies.md); [deployment-and-environments](../research/domains/deployment-and-environments.md) F8 |
| DP-05 | A pinned stable Rust toolchain builds the tokenizer shim on Linux, Windows and macOS. `Cargo.lock` is committed. If the shim breaks a platform, the build switches to tokenizers-cpp and the change is recorded as a decision | Must | CI matrix on three OSes | M1 | [ADR-0018](../adr/0018-build-and-dependencies.md), [ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md); [D11](../decisions.md) |
| DP-06 | Cross-compiled and release builds turn off host-specific tuning (no `-march=native`). CPU speed comes from the variant dispatch in NFR-SC31 | Must | CI check of compile flags in release presets | M3 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F6, F7 |
| DP-07 | Python is never needed to build or run the `ulie` binary. Python is used only in `tools/` and tests | Must | Clean-container build and run with no Python installed | M1 | [D9](../decisions.md); NG-13 |

Pinning of every dependency is NFR-S25. Toolchain versions are pinned per NFR-SC33 and listed in the
[toolchain matrix](../nfr.md#toolchain-matrix). Linux compiler versions are still open there (pin at M1).

## 15.4 Release archives

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| DP-08 | Each release ships one archive per backend and platform: tar.gz on Linux and macOS, zip on Windows. The name states version, OS, arch and backend, for example `ulie-1.0.0-linux-x64-cuda13.tar.gz` | Must | Release script test checks names and contents | M3 | [recommended-stack](../research/recommended-stack.md) §12; [deployment-and-environments](../research/domains/deployment-and-environments.md) F7 |
| DP-09 | An archive is self-contained: unpack anywhere and run. On Linux the binary finds its libraries through `RPATH=$ORIGIN`. On Windows the DLLs sit beside `ulie.exe`. No environment variable or `LD_LIBRARY_PATH` is needed | Must | Clean-machine test: unpack into a user directory, run `ulie info` and a generate call (UC-11) | M3 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F8 |
| DP-10 | One CPU archive per OS and arch carries all CPU variants (AVX2 baseline, AVX-512). The variant libraries sit next to the executable, so dispatch can find them | Must | Archive content test. Run on an AVX2 and an AVX-512 runner (NFR-SC31) | M3 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F6 (llama.cpp issue #17491) |
| DP-11 | GPU archives bundle only the vendor runtime libraries ULIE uses that the vendor allows us to ship: for CUDA, files on Attachment A of the CUDA EULA (cudart, cuBLAS, cuBLASLt), unmodified. nvcc and other SDK tools are never shipped. The GPU driver is never shipped | Must | Release script checks bundled files against an allow-list. Licence review at each milestone | M3 | [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) §4 |
| DP-12 | The CUDA archive is built for sm_75 to sm_90 plus PTX (NFR-SC27). The minimum driver for each archive is written in the release notes and checked at start-up (NFR-R13) | Must | Release-note check. Start-up test with a mocked old driver | M3 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F1 |
| DP-13 | Every archive contains `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES` and the release SBOM (NFR-S28) | Must | Release script checks the files exist and are non-empty | M3 | [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) |
| DP-14 | Each release publishes a `SHA256SUMS` file covering all archives | Should | Release script verifies the sums after upload | M3 | Own proposal, no research source; adds to the provenance in [security-and-supply-chain F9](../research/domains/security-and-supply-chain.md) and NFR-S29 |
| DP-15 | Versions follow SemVer 2.0.0. Each release has a Keep a Changelog entry. Config keys, flags, env vars, API fields and metric names are removed only through the stages deprecated → off by default → removed, one minor release per stage, never in a patch release | Must | Release checklist. Deprecation test as in NFR-LG22 | M3 | [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) (vLLM policy, S19) |
| DP-16 | `ulie --version` prints version, git commit, build type and compiled-in backends; it is the first line of `ulie info` | Must | CLI test | M1 | [deployment-and-environments](../research/domains/deployment-and-environments.md) "Further concrete choices" |
| DP-17 | Prebuilt Tier 2 archives (Linux arm64 CPU, macOS arm64 CPU, Windows x64 CUDA, Linux ROCm) are attached to releases. They carry the tier and "no performance claims" in the release notes | Should | Release checklist. Each archive passes the same smoke test as its CI job | M5 | [ADR-0008](../adr/0008-platform-support-tiers.md); NFR-SC28 to NFR-SC30 |

**No Windows machine.** The owner has no Windows machine (assumed in
[deployment-and-environments](../research/domains/deployment-and-environments.md) F10; owner to
confirm). Windows archives are checked on GitHub's Windows runners (CPU) only.

## 15.5 Install without admin rights, run offline

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| DP-18 | A normal user can install and run ULIE from an archive with no admin rights and no system changes. The only admin step is the GPU driver, which is the user's job | Must | Clean-machine test as a non-admin user on Linux (CI) and Windows (CI runner) (UC-11) | M3 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F8 |
| DP-19 | ULIE makes no network calls at run time by default. Models are read from a local path or the standard Hugging Face cache (NFR-S09). A missing file is an error naming the file, never a silent download | Must | Run the full smoke test with networking off (`unshare -n` on Linux, `--network none` in Docker) | M1 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F8 |
| DP-20 | Fetching models is a separate, explicit step with `hf download`. ULIE has no download command in v1 (FR-M33). If one is added later, it follows NFR-R17 (retry, resume) and NFR-S10 (hash check) | Later | Download test with a pinned `repo@commit`, when a download command is added | after v1.0 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F8; NFR-S09 |
| DP-21 | An air-gapped host can be set up from three things copied in: the archive (or a `docker save` image tar), the model folder, and nothing else | Must | Documented walkthrough, run once with networking off. `docker save` / `docker load` is standard Docker but was not re-checked by the research | M3 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F8 |
| DP-22 | No telemetry, update checks or "phone home" of any kind | Must | Network-off test (DP-19) plus code review: no outbound HTTP client in `src/` | M1 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F8 |

## 15.6 Docker images

How GPU passthrough works is the same for every vendor: the host keeps the kernel driver; the
container brings the user-space runtime. NVIDIA uses the NVIDIA Container Toolkit (1.20.2,
CDI mode by default). AMD passes `/dev/kfd` and `/dev/dri`
([deployment-and-environments](../research/domains/deployment-and-environments.md) F5).

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| DP-23 | A **CPU image** and a **CUDA image** are built and tested for every release from M3 on. The CPU image is published on `ghcr.io`. Publishing the built CUDA image is subject to DP-61 and [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md) §3: until the licence check is cleared, the CUDA Dockerfile is published and the image is built and tested but not pushed | Must | Release checklist; CPU image visible on `ghcr.io` with the release tag; CUDA image test log committed | M3 | [D19](../decisions.md), [ADR-0014](../adr/0014-deployment-and-hosting.md) |
| DP-24 | A **ROCm image** is published once the MI300X milestone run passes (NFR-SC30) | Should | Image runs the test suite on the rented MI300X | M5 | [D19](../decisions.md), [ADR-0014](../adr/0014-deployment-and-hosting.md) |
| DP-25 | Images use a multi-stage build: a pinned build image compiles ULIE; a slim runtime image holds only the binary, its libraries and notices. No compiler, CUDA SDK tools, Python or source code in the runtime image | Must | Image test lists files: no `nvcc`, `gcc`, `python*`, `*.cpp` | M3 | [ADR-0014](../adr/0014-deployment-and-hosting.md); [deployment-and-environments](../research/domains/deployment-and-environments.md) "Reuse / abstract / build" |
| DP-26 | Runtime bases are the vendor runtime images (`nvidia/cuda:*-runtime-ubuntu24.04`, a ROCm runtime image) and a plain Ubuntu LTS for CPU, pinned by digest (NFR-S25). Exact tags are chosen at M3; the research did not verify them | Must | CI check: every `FROM` has an `@sha256:` digest | M3 | [deployment-and-environments](../research/domains/deployment-and-environments.md) "Reuse / abstract / build" |
| DP-27 | The image starts `ulie serve` as its entrypoint. All settings can be passed as `ULIE_*` env vars or args, with no wrapper script | Must | Image test: start with env vars only, check the effective config line (NFR-LG20) | M3 | [ADR-0013](../adr/0013-configuration-flags-env-yaml.md) |
| DP-28 | The model is mounted read-only from the host (for example `-v /models:/models:ro`). ULIE needs no write access to the model folder | Must | Image test with a read-only mount and a read-only root filesystem plus one writable temp dir | M3 | [ADR-0014](../adr/0014-deployment-and-hosting.md) |
| DP-29 | Inside a container, the start-up checks of NFR-R13 still apply: the CUDA or ROCm image started without a GPU passed in exits non-zero with a one-line diagnostic that names the missing `--gpus` / device flag | Must | Image test: run the CUDA image without `--gpus`; check message and exit code | M3 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F5; NFR-R13 |
| DP-30 | The image sets the listen host to `0.0.0.0` explicitly through its env defaults; outside images the default stays `127.0.0.1` (NFR-S12). The NFR-S12 warning still fires in the image when no API key is set | Must | Image test: no API key → warning line present | M3 | [security-and-supply-chain](../research/domains/security-and-supply-chain.md); NFR-S12 |
| DP-31 | The image declares a Docker `HEALTHCHECK` on `/health` and documents `/ready` for orchestrators (NFR-M09, NFR-M10) | Must | Image test: `docker inspect` shows the health status turning healthy after load | M3 | [reliability](../research/domains/reliability.md) |
| DP-32 | SIGTERM reaches ULIE as PID 1 (or through a tiny init), so drain works in the container (NFR-R30). The documented `docker stop` timeout is longer than `drain_timeout` | Must | `docker stop` under load: no request cut before the timeout; exit code 0 | M3 | [reliability](../research/domains/reliability.md); NFR-R30 |
| DP-33 | The CUDA image runs on a host with the NVIDIA Container Toolkit using either `--gpus all` or CDI (`--device nvidia.com/gpu=all`). The ROCm image runs with `--device /dev/kfd --device /dev/dri` | Must (CUDA); Should (ROCm) | Smoke test on a RunPod pod (CUDA, M3) and the MI300X pod (ROCm, M5) | M3 (M5) | [deployment-and-environments](../research/domains/deployment-and-environments.md) F5 |
| DP-34 | Each image is smoke-tested before release: start, `/ready` turns 200, one chat request through the `openai` SDK, SIGTERM drain. CPU image in CI on every merge to main; CUDA image on a rented RunPod pod at each milestone and release (Kaggle cannot run Docker) | Must | CI job (CPU). Manual release run with the log committed (CUDA) (UC-10) | M3 | [ADR-0014](../adr/0014-deployment-and-hosting.md); [deployment-and-environments](../research/domains/deployment-and-environments.md) F10 |
| DP-35 | Compressed image size is measured and published for each image at each release, next to vLLM's (about 7.1-7.3 GB for its `cu130` image, checked 2026-11-24). No size target is set before the first measurement | Should | Release script records `docker image ls` sizes | M3 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F5 |
| DP-36 | Image tags: the exact version (`1.0.0-cuda13`, `1.0.0-cpu`), the minor line (`1.0-cuda13`) and a moving `latest-*` tag. Docs and examples always use exact versions | Must | Release checklist | M3 | [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) (SemVer) |
| DP-37 | Images are built for `linux/amd64` in v1.0. A `linux/arm64` CPU image is optional | Must (amd64); Could (arm64) | Image manifest check | M3 (M5) | [deployment-and-environments](../research/domains/deployment-and-environments.md) F5, F7 |

**CUDA base-image terms.** Publishing an image derived from NVIDIA's CUDA images appears to be
allowed (vLLM does it), but the exact terms could not be read and are **unverified**
([licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) §4). This
is checked before the first public push (risk table below).

**Local Docker.** Docker on the dev laptop currently needs sudo. Rootless Docker fixes that and is
set up before M3 ([deployment-and-environments](../research/domains/deployment-and-environments.md) F10).

## 15.7 Kubernetes example

Kubernetes needs nothing from the engine beyond health, readiness, metrics and clean shutdown
([deployment-and-environments](../research/domains/deployment-and-environments.md) R11). GPU
scheduling is solved by vendor device plugins (`nvidia.com/gpu`, `amd.com/gpu`) or DRA, which is GA
since Kubernetes 1.34 (F5). So ULIE ships one tested example and no Kubernetes code.

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| DP-38 | `deploy/k8s/` holds one example: a Deployment, a Service, a ConfigMap for the YAML config file and a Secret for the API key, mounted as a file | Should | The manifest applies cleanly on kind | M5 | [ADR-0014](../adr/0014-deployment-and-hosting.md); NFR-S24 |
| DP-39 | The example sets a **startup probe** on `/health` long enough for model load, a **liveness probe** on `/health` and a **readiness probe** on `/ready` | Should | kind test: pod becomes Ready only after load; killing the engine fails liveness and restarts the pod | M5 | [reliability](../research/domains/reliability.md) (S12); NFR-M09, NFR-M10 |
| DP-40 | `terminationGracePeriodSeconds` (30 s default) is longer than `drain_timeout` (25 s default, NFR-R30) | Should | kind test: delete the pod under load; in-flight requests finish | M5 | [reliability](../research/domains/reliability.md); NFR-R30 |
| DP-41 | The example is tested on kind with the CPU image, by a CI job or a script whose output is committed | Should | CI job or scripted run log | M5 | [ADR-0014](../adr/0014-deployment-and-hosting.md); [feasibility](../research/feasibility.md) |
| DP-42 | A documented GPU variant requests `nvidia.com/gpu: 1` through the NVIDIA device plugin. It is marked untested in v1.0 | Could | Doc review | M5 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F5 |
| DP-43 | Scale-out is shown as `replicas: N` behind the Service, one model and one GPU per pod (NFR-SC23, NFR-SC24) | Should | kind test with 2 replicas: traffic reaches both | M5 | [ADR-0015](../adr/0015-no-database-in-v1.md); NFR-SC23 |
| DP-44 | Helm chart, operator, DRA driver, Gateway API Inference Extension integration | Won't | Scope review (NG-21) | n/a | [D19](../decisions.md); [deployment-and-environments](../research/domains/deployment-and-environments.md) F5 |

## 15.8 Configuration

One table of keys in the code generates the flags, the env var names and the YAML keys, so the
three cannot drift apart ([ADR-0013](../adr/0013-configuration-flags-env-yaml.md), risk mitigation).
This is the same idea as vLLM's `--config` file and llama.cpp's `LLAMA_ARG_*` env vars
([deployment-and-environments](../research/domains/deployment-and-environments.md) F9).

| Input | Example | Typical use |
|---|---|---|
| Flag | `--max-num-seqs 64` | Laptop, scripts, K8s `args:` |
| Env var | `ULIE_MAX_NUM_SEQS=64` | Docker `-e`, K8s `env:` |
| YAML file | `max-num-seqs: 64` in the file named by `--config` | Kept in git, K8s ConfigMap |
| Secret | `ULIE_API_KEY` or `--api-key-file /run/secrets/ulie_key` | Docker / K8s secrets (NFR-S24) |

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| DP-45 | Every setting is one key with three spellings: long flag `--name-of-key`, env var `ULIE_NAME_OF_KEY`, YAML key `name-of-key`. Key names use hyphens, never underscores. A dot groups nested keys: YAML `log.level` (or `level:` under `log:`) is flag `--log-level` and env `ULIE_LOG_LEVEL`. No setting exists in only one input. This section owns the key rules (DP-45 to DP-54); [section 9](api.md) lists the API limit keys | Must | Unit test over the key table: each key sets the same final value through each input (UC-12) | M1 | [D18](../decisions.md); [ADR-0013](../adr/0013-configuration-flags-env-yaml.md) |
| DP-46 | Precedence is CLI > env > file > built-in default | Must | Unit test with a key set in all four places | M1 | [D18](../decisions.md); [ADR-0013](../adr/0013-configuration-flags-env-yaml.md) |
| DP-47 | The optional config file is YAML, read with yaml-cpp (pinned), and named by `--config <path>` or `ULIE_CONFIG` | Must | Config test with a sample file in `deploy/` | M1 | [D18](../decisions.md) (brief's choice); [deployment-and-environments](../research/domains/deployment-and-environments.md) S19 |
| DP-48 | YAML values are parsed with a strict type per key. Implicit YAML conversions (for example `no` to false for a string key) are errors | Must | Negative tests: `no`, `on`, `1e3`, `~` for keys of each type | M1 | [ADR-0013](../adr/0013-configuration-flags-env-yaml.md); [deployment-and-environments](../research/domains/deployment-and-environments.md) F9 |
| DP-49 | Unknown keys and bad values are errors in every input (flag, `ULIE_*` env var, file). The error names the key, the input and the nearest valid key, and ULIE exits non-zero **before** loading the model | Must | Negative tests per input; time to error < 1 s with a large model path given | M1 | [D18](../decisions.md); [ADR-0013](../adr/0013-configuration-flags-env-yaml.md) |
| DP-50 | The file carries a `version:` key from the first release. A missing or unknown version is an error. When the schema changes, an older version is upgraded step by step with one warning | Must (key, error); Should (upgrade) | Negative test; upgrade test once a v2 schema exists | M1 (M5) | [ADR-0013](../adr/0013-configuration-flags-env-yaml.md); [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) (config migration) |
| DP-51 | A sample file `deploy/ulie.example.yaml` lists every key at its default with a one-line comment. It is generated from the key table and passes validation | Should | CI check: regenerate and diff; load the sample with `--print-config` | M1 | [ADR-0013](../adr/0013-configuration-flags-env-yaml.md) |
| DP-52 | `ulie <command> --print-config` (for example `ulie serve --print-config`) prints every key with its final value and its source (`cli`, `env`, `file`, `default`), secrets masked, then exits without loading the model. It uses the same data as the `effective_config` log line (NFR-LG20). The flag's place in the CLI is listed in [section 9](api.md) | Must | CLI test against the key table; secret masking test | M1 | [ADR-0013](../adr/0013-configuration-flags-env-yaml.md) |
| DP-53 | `ulie serve --help` lists every key with its env var name, type and default | Must | CLI test: help text covers every key in the table | M1 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F9 |
| DP-54 | The repo has a generated reference page of all keys (name, flag, env var, type, default, since-version, deprecation status), rebuilt from the key table | Should | CI check: the committed page matches the generated one | M3 | [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) (deprecation policy) |
| DP-55 | ULIE reads `HF_HOME` / `HF_HUB_CACHE` and `HF_HUB_OFFLINE` with their standard Hugging Face meaning, so the HF cache is shared with `hf download` | Should | Test with a custom `HF_HOME` | M1 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F8 (S21) |
| DP-56 | No config reload while running. A change needs a restart (drain, then start) | Won't | Docs statement | n/a | [ADR-0013](../adr/0013-configuration-flags-env-yaml.md), [D18](../decisions.md); one model per process (NFR-SC07) makes restart the simple path. API keys are rotated the same way: edit the key file, then restart |

## 15.9 Hosting and release flow

| What | Where | Cost | Source |
|---|---|---|---|
| Code, issues, CPU CI, releases, attestations | GitHub (repo still named `tinyserve`) | Free on public repos; private repos get $12/month of compute on GitHub Free | [recommended-stack](../research/recommended-stack.md) §12 |
| Container images | GitHub Container Registry (`ghcr.io`) | Not covered by the research (check before first push) | [ADR-0014](../adr/0014-deployment-and-hosting.md) |
| GPU development and tests | Kaggle T4 (free); RunPod / Vast.ai (RTX 3090 / 4090 / L4, MI300X at $2.39/h); Modal (scheduled T4 jobs, about $0.59/h) | About $15-30 for the Docker work at M3 | [ADR-0014](../adr/0014-deployment-and-hosting.md); [recommended-stack](../research/recommended-stack.md) "Backend plan by phase" |
| Managed cloud serving | None in v1 | – | [ADR-0014](../adr/0014-deployment-and-hosting.md) |

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| DP-57 | Releases are built by a GitHub Actions workflow from a signed-off tag, not from a laptop. Archives and images come from the same commit | Must | Release workflow log; `ulie --version` commit matches the tag | M3 | [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) |
| DP-58 | GPU archives and images are built in CI (compile only) and tested by hand on rented GPUs before the release is published. The test log is committed under the release | Must | Release checklist: link to the committed log | M3 | [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) (GPU CI cost); [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| DP-59 | Release builds use a build image pinned by digest, so a later rebuild of the same tag uses the same compilers and SDKs | Should | Rebuild a tag twice; compare `ulie info` toolchain lines (NFR-SC33) | M5 | [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) (reproducible builds) |
| DP-60 | The repo is made public before heavy CI use and before the first public image push. This is the owner's action | Must | Repo visibility at M3 close | M3 | [ADR-0014](../adr/0014-deployment-and-hosting.md) (risk); [D5](../decisions.md) |
| DP-61 | GHCR limits and pricing, and the CUDA base-image distribution terms, are checked and recorded before the first public image push | Must | Dated note in `docs/decisions.md` | M3 | [ADR-0014](../adr/0014-deployment-and-hosting.md); [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) §4 |
| DP-62 | The README has an install page with one tested recipe each for: archive, CPU Docker, CUDA Docker, build from source, and (from M5) Kubernetes on kind | Must | Each recipe is the script used by its smoke test, so the docs cannot go stale | M3 (M5) | [deployment-and-environments](../research/domains/deployment-and-environments.md) |
| DP-63 | Managed hosting, a hosted demo endpoint, OS packages (`.deb`, `.rpm`, `.msi`, Homebrew) and a pip wheel | Won't | Scope review | n/a | [ADR-0014](../adr/0014-deployment-and-hosting.md) (no managed serving); NG-13 (no Python bindings). OS packages are not covered by the research; archives already meet the no-admin goal (F8) |

**Licences, notices and reproducible builds.** The policy and its reasons are in
[section 16](licensing-and-maintenance.md). These rows make it checkable.

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| DP-64 | Every source file we write has `SPDX-License-Identifier: Apache-2.0`. The repo has `LICENSE` and `NOTICE` | Must | `reuse lint` (or ScanCode) in CPU CI | M1 | [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md), [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) (recommendation 1) |
| DP-65 | No dependency with a Block-class licence (GPL, AGPL, SSPL, Commons Clause, non-commercial) is linked or shipped. A Review-class dependency needs a written owner decision first | Must | CI job checks the hand-kept dependency list and the SBOM against the policy table and fails on a blocked licence | M1 | [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md), [ADR-0018](../adr/0018-build-and-dependencies.md) |
| DP-66 | Each entry in the hand-kept dependency list names its licence, version, URL and hash | Must | The DP-65 job fails on a missing field | M1 | [ADR-0018](../adr/0018-build-and-dependencies.md), [D21](../decisions.md) |
| DP-67 | Code copied from another project keeps its licence notice, has a comment naming its origin, and is listed in `THIRD_PARTY_NOTICES` | Must | Review at each port; the DP-64 lint flags files with a second SPDX identifier, which must appear in the notices | M1 | [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md), [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) §1 |
| DP-68 | No model weights are committed to git. Models are fetched by pinned revision | Must | CI check rejects `.safetensors`, `.gguf`, `.bin` and `.pt` files in the tree (small synthetic test fixtures excepted by path) | M1 | [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) (recommendation 4) |
| DP-69 | Every file format we own carries a format version from its first release: results JSON and `environment.json` (format owned by NFR-P02), and any later cache file. A reader refuses an unknown version with a clear message. The config file's `version:` key is DP-50 | Must | Unit test per format with a wrong version | M1 | [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) §9, [ADR-0013](../adr/0013-configuration-flags-env-yaml.md) |
| DP-70 | Release builds set `SOURCE_DATE_EPOCH` and `-ffile-prefix-map`, so the same tag gives the same versions and, on CPU, the same bytes. Bit-identical CUDA binaries are not a goal (nvcc determinism is unverified) | Could | Rebuild a tag twice; compare CPU archive hashes | M5 | [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) §10 |

## 15.10 What each milestone checks

| Milestone | Deployment checks | Hardware |
|---|---|---|
| M1 | DP-01 to DP-05, DP-07, DP-16, DP-19, DP-22, DP-45 to DP-53, DP-55, DP-64 to DP-69 | Laptop, free CI runners |
| M2 | DP-02 (CUDA and ROCm compile-only presets) | Kaggle T4, ROCm container in CI |
| M3 | Archives DP-06, DP-08 to DP-15, DP-18, DP-21; Docker DP-23, DP-25 to DP-37; config DP-54; release flow DP-57, DP-58, DP-60 to DP-62 | RunPod L4 or RTX 3090/4090 for the CUDA image; laptop for the CPU image |
| M4 | Re-run the M3 image and archive smoke tests on the release candidate | Kaggle T4; rented GPU |
| M5 | DP-17, DP-24, DP-33 (ROCm), DP-37 (arm64), DP-38 to DP-43, DP-50 (upgrade), DP-59, DP-62 (Kubernetes), DP-70 | MI300X ($2.39/h); kind on the laptop |

## 15.11 Risks and open points

| Risk or open point | Effect | Mitigation | Source |
|---|---|---|---|
| Kaggle's T4 driver may be below 580, so a CUDA 13 build will not run there | No free GPU tests for the primary build | Record `nvidia-smi` in the phase 0b Kaggle driver check; ship a CUDA 12.x archive and image too (NFR-SC34) | [deployment-and-environments](../research/domains/deployment-and-environments.md) F1 |
| CUDA base-image distribution terms are unverified | Public CUDA images might break NVIDIA's terms | DP-61 check before the first push; fall back to a plain Ubuntu base plus only Attachment A libraries | [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) §4 |
| GHCR limits and pricing are not researched | Image pushes could cost money or hit limits | DP-61 check | [ADR-0014](../adr/0014-deployment-and-hosting.md) |
| Docker needs sudo on the dev laptop | Images cannot be tested locally | Set up rootless Docker before M3 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F10 |
| Kaggle and Colab cannot run Docker | Every CUDA image test costs rented time | Batch image tests into milestone runs; budget $15-30 for M3 | [ADR-0014](../adr/0014-deployment-and-hosting.md) |
| No Windows machine | Windows archives tested only on CI runners, CPU only | Windows + CUDA stays Tier 2, built not GPU-tested (NFR-SC29) | [deployment-and-environments](../research/domains/deployment-and-environments.md) F10 |
| Large CUDA libraries make archives and images big | Slow pulls on rented pods cost time and money | Measure and publish sizes (DP-35); ship only the libraries in use (DP-11) | [deployment-and-environments](../research/domains/deployment-and-environments.md) "Risks" |
| Exact base-image tags and Linux compiler versions are not set by the research | Builds not yet fully pinned | Pin at M1 (compilers) and M3 (images); record in `docs/decisions.md` | [nfr.md toolchain matrix](../nfr.md#toolchain-matrix) |
| GCP ends T4 support on 2027-08-01 | Free test GPU may disappear | L4 (sm_89) is already in the rented test set | [deployment-and-environments](../research/domains/deployment-and-environments.md) F1 |
