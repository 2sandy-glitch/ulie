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
.PHONY: help configure build test format format-check asan tsan clean build-image

help:
	@echo "ULIE make targets (thin wrapper over CMakePresets.json):"
	@echo "  configure     cmake --preset \$$PRESET"
	@echo "  build         configure, then build"
	@echo "  test          configure, build, then ctest"
	@echo "  asan          test with PRESET=cpu-asan (AddressSanitizer + UBSan)"
	@echo "  tsan          test with PRESET=cpu-tsan (ThreadSanitizer)"
	@echo "  format        clang-format every tracked C++/CUDA file in place"
	@echo "  format-check  fail if any tracked C++/CUDA file is not clang-format clean"
	@echo "  clean         remove build/"
	@echo "  build-image   build the ulie-build:local developer image"
	@echo "Variables: PRESET=$(PRESET) JOBS=$(JOBS) IN_DOCKER=$(IN_DOCKER) BUILD_DIR=$(BUILD_DIR)"
	@echo "           CMAKE_ARGS='-DULIE_WERROR=ON' adds options to the configure step"
	@echo "Presets: cpu cpu-debug cpu-asan cpu-tsan cuda hip"

build-image:
	docker build -f docker/Dockerfile.build -t $(IMAGE) .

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
