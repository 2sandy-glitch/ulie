# Thin wrapper over the CMake presets for Linux and macOS. Windows: use the cmake/ctest commands
# in docs/developer-guide/building.md from a Developer PowerShell.
#
#   make test                  configure + build + ctest for PRESET (default cpu)
#   make test PRESET=cpu-debug
#   make test IN_DOCKER=1      the same inside the ulie-build:local image (make build-image first)

PRESET     ?= cpu
JOBS       ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
IN_DOCKER  ?= 0
IMAGE      ?= ulie-build:local
CMAKE_ARGS ?=

# Docker builds get their own build folders: the compilers and paths inside the image differ
# from the host, and one CMake cache cannot serve both.
ifeq ($(IN_DOCKER),1)
BUILD_PREFIX ?= build/docker-
else
BUILD_PREFIX ?= build/
endif
BUILD_DIR = $(BUILD_PREFIX)$(PRESET)

# Tracked and new (not ignored) files; spikes/ opts out through spikes/.clang-format.
FORMAT_FILES = git ls-files --cached --others --exclude-standard -- '*.h' '*.hpp' '*.cpp' '*.cu' '*.cuh'

.DEFAULT_GOAL := help
.PHONY: help configure build test invariance fuzz format format-check asan tsan clean build-image \
        images image-test guards hooks \
        goldens-venv goldens goldens-check gguf-refs-venv gguf-refs sdk-venv gpu-report

# Sanitizer run-time options for `make asan` / `make tsan` (CI sets the same): stop at the first
# report and print a stack, so any finding fails the test. A value already in the environment wins.
export ASAN_OPTIONS  ?= halt_on_error=1:abort_on_error=0:detect_leaks=1
export UBSAN_OPTIONS ?= halt_on_error=1:print_stacktrace=1
export TSAN_OPTIONS  ?= halt_on_error=1:second_deadlock_stack=1

help:
	@echo "ULIE make targets (thin wrapper over CMakePresets.json):"
	@echo "  configure     cmake --preset \$$PRESET"
	@echo "  build         configure, then build"
	@echo "  test          configure, build, then ctest"
	@echo "  asan          test with PRESET=cpu-asan (AddressSanitizer + UBSan)"
	@echo "  tsan          test with PRESET=cpu-tsan (ThreadSanitizer)"
	@echo "  invariance    build, then only the invariance tests (batch, chunking, prefix cache,"
	@echo "                preemption: output must not change, bit for bit; T32)"
	@echo "  fuzz          Clang fuzz build in build/fuzz, then FUZZ_SECONDS per target (T32)"
	@echo "  fuzz-rust     cargo fuzz on the Rust GGUF parser for FUZZ_SECONDS (nightly Rust, #151)"
	@echo "  rust-lint     rustfmt and clippy on every crate; any finding fails"
	@echo "  format        clang-format every tracked C++/CUDA file in place"
	@echo "  format-check  fail if any tracked C++/CUDA file is not clang-format clean"
	@echo "  guards        vendor isolation (D31) and golden lock (D27) checks"
	@echo "  hooks         copy scripts/hooks/pre-commit into .git/hooks/ (no git config change)"
	@echo "  goldens-venv  create tools/golden/.venv with uv (pinned, CPU torch)"
	@echo "  goldens       write HF golden files into tests/golden/ (T06; Santhosh reviews and locks)"
	@echo "  gguf-refs     write llama.cpp dequant references into tests/golden/gguf-dequant/ (T42)"
	@echo "  goldens-check re-verify golden file hashes against the manifests"
	@echo "  sdk-venv      create tools/sdk-test/.venv with uv (pinned openai SDK, T17)"
	@echo "  gpu-report    GPU kernel registers/spills/occupancy (GPU_PRESET=cuda or hip, T26)"
	@echo "  clean         remove build/"
	@echo "  build-image   build the ulie-build:local developer image"
	@echo "  images        build the runtime images ulie:cpu ulie:cuda ulie:rocm (or IMAGES=cpu)"
	@echo "  image-test    check them: non-root, no weights, SDK test (needs sdk-venv; MODEL_DIR=...)"
	@echo "Variables: PRESET=$(PRESET) JOBS=$(JOBS) IN_DOCKER=$(IN_DOCKER) BUILD_DIR=$(BUILD_DIR)"
	@echo "           CMAKE_ARGS='-DULIE_WERROR=ON' adds options to the configure step"
	@echo "Presets: cpu cpu-debug cpu-asan cpu-tsan cuda hip"

build-image:
	docker build -f docker/Dockerfile.build -t $(IMAGE) .

# Runtime images (ST5, docker/README.md). MODEL_DIR adds a run with a real model, with the extra
# `docker run` flags in RUN_ARGS (a GPU: RUN_ARGS='--gpus all -e ULIE_DEVICE=cuda:0').
IMAGES    ?= cpu cuda rocm
MODEL_DIR ?=
RUN_ARGS  ?=

images:
	set -e; for i in $(IMAGES); do \
		docker build -f docker/Dockerfile.$$i --build-arg JOBS=$(JOBS) -t ulie:$$i .; done

image-test:
	set -e; for i in $(IMAGES); do docker/test_image.sh ulie:$$i '$(MODEL_DIR)' $(RUN_ARGS); done

# Rust format and lints (#151). The fuzz crate is a development tool, but a target that no longer
# compiles should show here. Needs `rustup component add clippy rustfmt`.
RUST_CRATES = src/loader/gguf/rust src/loader/gguf/rust/fuzz src/tokenizer/shim

.PHONY: rust-lint
rust-lint:
	set -e; for crate in $(RUST_CRATES); do echo "== $$crate"; \
	  cargo fmt --manifest-path $$crate/Cargo.toml -- --check; \
	  cargo clippy --locked --all-targets --manifest-path $$crate/Cargo.toml \
	    --target-dir build/rust-lint -- -D warnings; \
	done

# libFuzzer on the safe-Rust GGUF parser alone (#151): cargo-fuzz needs a nightly toolchain, pinned
# here by date; the normal build does not. New inputs and crashes stay in build/fuzz-rust.
RUST_FUZZ_TOOLCHAIN ?= nightly-2026-12-20
RUST_FUZZ_DIR = $(CURDIR)/build/fuzz-rust

.PHONY: fuzz-rust
fuzz-rust:
	mkdir -p $(RUST_FUZZ_DIR)/corpus $(RUST_FUZZ_DIR)/artifacts
	cd src/loader/gguf/rust && cargo +$(RUST_FUZZ_TOOLCHAIN) fuzz run parse \
	  --target-dir $(RUST_FUZZ_DIR)/target $(RUST_FUZZ_DIR)/corpus $(CURDIR)/tests/fuzz/corpus/gguf -- \
	  -artifact_prefix=$(RUST_FUZZ_DIR)/artifacts/ -dict=$(CURDIR)/tests/fuzz/gguf.dict \
	  -use_value_profile=1 -timeout=10 -rss_limit_mb=1024 -print_final_stats=1 \
	  -max_total_time=$(FUZZ_SECONDS)

# Guards run on the host in every mode: they need only bash and git.
guards:
	bash scripts/check_vendor_isolation.sh
	bash scripts/check_golden_lock.sh

# Golden files (T06, D27). Python is used here only, at development time. Downloads the pinned
# models into the Hugging Face cache. The output under tests/golden/ is locked: Santhosh reviews it
# and commits it himself with ULIE_GOLDEN_OK=1.
GOLDEN_VENV  ?= tools/golden/.venv
GOLDEN_PY    = $(GOLDEN_VENV)/bin/python
GOLDEN_OUT   ?= tests/golden
TORCH_INDEX  ?= https://download.pytorch.org/whl/cpu

$(GOLDEN_PY):
	uv venv --python 3.12 $(GOLDEN_VENV)
	VIRTUAL_ENV=$(GOLDEN_VENV) uv pip install -r tools/golden/requirements.txt \
		--index-url https://pypi.org/simple --extra-index-url $(TORCH_INDEX) \
		--index-strategy unsafe-best-match

goldens-venv: $(GOLDEN_PY)

goldens: $(GOLDEN_PY)
	$(GOLDEN_PY) tools/golden/make_goldens.py --out $(GOLDEN_OUT)
	$(GOLDEN_PY) tools/golden/check_goldens.py $(GOLDEN_OUT)

GGUF_VENV  = tools/gguf/.venv
GGUF_PY    = $(GGUF_VENV)/bin/python
GGUF_TYPES ?= F32,F16,BF16,Q8_0

$(GGUF_PY):
	uv venv --python 3.12 $(GGUF_VENV)
	VIRTUAL_ENV=$(GGUF_VENV) uv pip install -r tools/gguf/requirements.txt

gguf-refs-venv: $(GGUF_PY)

gguf-refs: $(GGUF_PY)
	$(GGUF_PY) tools/gguf/make_dequant_refs.py --types $(GGUF_TYPES)

goldens-check:
	python3 tools/golden/check_goldens.py $(GOLDEN_OUT)

# The openai SDK test (T17): a pinned venv for tools/sdk-test/run_sdk_test.py (ctest -L sdk).
SDK_VENV ?= tools/sdk-test/.venv

sdk-venv:
	uv venv --python 3.12 $(SDK_VENV)
	VIRTUAL_ENV=$(SDK_VENV) uv pip install -r tools/sdk-test/requirements.txt
	touch $(SDK_VENV)/.ulie-ready

# Copies the hook; never sets core.hooksPath. Refuses to overwrite a different existing hook.
hooks:
	@dest="$$(git rev-parse --git-path hooks)/pre-commit"; \
	if [ -f "$$dest" ] && ! cmp -s scripts/hooks/pre-commit "$$dest"; then \
		echo "$$dest exists and differs; move it away first"; exit 1; \
	fi; \
	mkdir -p "$$(dirname "$$dest")" && cp scripts/hooks/pre-commit "$$dest" && \
	chmod +x "$$dest" && echo "Installed $$dest"

# GPU kernel resource report (T26): rebuilds the GPU backend in its own folder with
# ULIE_GPU_RESOURCE_REMARKS=ON so the build log has every kernel, then writes
# build/gpu-report-<preset>/gpu-resources.{json,md}. Fails when a kernel spills over
# cmake/gpu_resource_limits.json. Host only (needs nvcc + cuobjdump, or ROCm).
GPU_PRESET ?= cuda
GPU_REPORT_DIR = build/gpu-report-$(GPU_PRESET)

gpu-report:
	cmake --preset $(GPU_PRESET) -B $(GPU_REPORT_DIR) -DULIE_GPU_RESOURCE_REMARKS=ON $(CMAKE_ARGS)
	cmake --build $(GPU_REPORT_DIR) --target ulie_backend_$(GPU_PRESET) --clean-first -j $(JOBS) \
		> $(GPU_REPORT_DIR)/gpu-build.log 2>&1; rc=$$?; tail -n 3 $(GPU_REPORT_DIR)/gpu-build.log; \
		exit $$rc
	python3 scripts/gpu_resource_report.py $(GPU_PRESET) --build-dir $(GPU_REPORT_DIR) \
		--log $(GPU_REPORT_DIR)/gpu-build.log \
		--hip-archs "$$(sed -n 's/^CMAKE_HIP_ARCHITECTURES:[A-Z]*=//p' $(GPU_REPORT_DIR)/CMakeCache.txt)" \
		--json $(GPU_REPORT_DIR)/gpu-resources.json --markdown $(GPU_REPORT_DIR)/gpu-resources.md
	@cat $(GPU_REPORT_DIR)/gpu-resources.md

ifeq ($(IN_DOCKER),1)

# Re-run the same target inside the image, as the calling user, with the repo at /work.
configure build test format format-check asan tsan clean:
	docker run --rm -u "$$(id -u):$$(id -g)" -v "$(CURDIR):/work" -w /work $(IMAGE) \
		make $@ PRESET=$(PRESET) JOBS=$(JOBS) BUILD_PREFIX=$(BUILD_PREFIX) CMAKE_ARGS="$(CMAKE_ARGS)"

else

configure:
	cmake --preset $(PRESET) -B $(BUILD_DIR) $(CMAKE_ARGS)

build: configure
	cmake --build $(BUILD_DIR) -j $(JOBS)

test: build
	ctest --test-dir $(BUILD_DIR) --output-on-failure --no-tests=error -j $(JOBS)

# The invariance suite (T32): output must not change with batch size, chunked prefill, the
# prefix cache or preemption. Tiny-model engine tests always run; the real-model batch test skips
# when the goldens are absent.
INVARIANCE_LIST = BatchedEqualsAloneBitwise ChunkedPrefillOnEqualsOffBitwise \
                  PrefixCacheOnEqualsOffBitwise RecomputePreemptionStillEqualsAlone \
                  EveryPromptInABatchEqualsItAloneBitwise
EMPTY :=
SPACE := $(EMPTY) $(EMPTY)
INVARIANCE_TESTS = $(subst $(SPACE),|,$(strip $(INVARIANCE_LIST)))

invariance: build
	ctest --test-dir $(BUILD_DIR) --output-on-failure --no-tests=error -j $(JOBS) \
	  -R '$(INVARIANCE_TESTS)'

FUZZ_SECONDS ?= 60
FUZZ_TARGETS = safetensors_fuzz kv_ops_fuzz model_config_fuzz request_json_fuzz chat_template_fuzz \
               gguf_fuzz gguf_diff_fuzz

FUZZ_TARGETS += gguf_model_fuzz  # what follows the GGUF parser (RFC-0009)

fuzz:
	CC=clang CXX=clang++ cmake -S . -B build/fuzz -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
	  -DULIE_BUILD_FUZZERS=ON $(CMAKE_ARGS)
	cmake --build build/fuzz -j $(JOBS) --target $(FUZZ_TARGETS)
	scripts/run_fuzzers.sh build/fuzz $(FUZZ_SECONDS)

asan:
	$(MAKE) test PRESET=cpu-asan

tsan:
	$(MAKE) test PRESET=cpu-tsan

format:
	$(FORMAT_FILES) | xargs clang-format -i

format-check:
	$(FORMAT_FILES) | xargs clang-format --dry-run --Werror

clean:
	rm -rf build

endif
