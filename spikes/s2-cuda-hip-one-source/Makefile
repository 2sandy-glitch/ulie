# Spike S2 build. Outputs go to build/ (git-ignored).
#   make cpu-check                      CPU reference self-check (any C++17 compiler)
#   make lint                           grep for CUDA-only habits
#   make cuda  CUDA_ARCHS="75"          build GPU test with nvcc   (run: build/s2_cuda)
#   make hip   HIP_ARCHS="gfx942"       build GPU test with hipcc  (run: build/s2_hip)
#   make cuda-compile / hip-compile     compile-only for many targets (no GPU needed)
#   make docker-cuda-compile / docker-hip-compile   same, inside pinned vendor containers

# CXX: make's built-in default (c++ or g++, depends on the make build). Override: make cpu-check CXX=clang++
NVCC       ?= nvcc
HIPCC      ?= hipcc
CUDA_ARCHS ?= 75
HIP_ARCHS  ?= gfx942
# Compile-only target sets: Turing, Ampere, Ada (+ PTX) / CDNA3 wave64, RDNA3 wave32, CDNA2, RDNA4.
CUDA_ALL   ?= 75 80 86 89
HIP_ALL    ?= gfx942 gfx90a gfx1100 gfx1201

CUDA_IMAGE ?= nvidia/cuda:13.5.0-devel-ubuntu24.04
ROCM_IMAGE ?= rocm/dev-ubuntu-24.04:10.2.0-full

SRC  = test_main.cu
DEPS = vendor.h kernels.cuh ref.h half_host.h safetensors.h fixture.h test_main.cu
NVFLAGS  = -O2 -std=c++17 -Xcompiler -Wall
HIPFLAGS = -O2 -std=c++17 -Wall

build:
	mkdir -p build

cpu-check: build cpu_check.cpp ref.h half_host.h safetensors.h fixture.h
	$(CXX) -O2 -std=c++17 -Wall -Wextra -o build/cpu_check cpu_check.cpp
	./build/cpu_check

lint:
	bash lint.sh

cuda: build $(DEPS)
	$(NVCC) $(NVFLAGS) $(foreach a,$(CUDA_ARCHS),-gencode arch=compute_$(a),code=sm_$(a)) -o build/s2_cuda $(SRC)

hip: build $(DEPS)
	$(HIPCC) $(HIPFLAGS) -x hip $(foreach a,$(HIP_ARCHS),--offload-arch=$(a)) -o build/s2_hip $(SRC)

cuda-compile: build $(DEPS)
	$(NVCC) $(NVFLAGS) $(foreach a,$(CUDA_ALL),-gencode arch=compute_$(a),code=sm_$(a)) \
	  -gencode arch=compute_89,code=compute_89 -o build/s2_cuda_all $(SRC)
	@echo "cuda-compile: OK for sm_$(CUDA_ALL) + PTX"

hip-compile: build $(DEPS)
	$(HIPCC) $(HIPFLAGS) -x hip $(foreach a,$(HIP_ALL),--offload-arch=$(a)) -o build/s2_hip_all $(SRC)
	@echo "hip-compile: OK for $(HIP_ALL)"

docker-cuda-compile:
	docker run --rm -u $$(id -u):$$(id -g) -v $(CURDIR):/s2 -w /s2 $(CUDA_IMAGE) \
	  bash -c 'nvcc --version | tail -2 && make cuda-compile && make cpu-check'

docker-hip-compile:
	docker run --rm -u $$(id -u):$$(id -g) -v $(CURDIR):/s2 -w /s2 $(ROCM_IMAGE) \
	  bash -c 'hipcc --version | head -3 && make hip-compile'

clean:
	rm -rf build

.PHONY: cpu-check lint cuda hip cuda-compile hip-compile docker-cuda-compile docker-hip-compile clean
