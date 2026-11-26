# Spike S1 build. Needs nvcc (CUDA 12.x or 13.x) and the FlashInfer headers (run ./fetch_flashinfer.sh).
NVCC        ?= nvcc
FI_DIR      ?= third_party/flashinfer
# sm_75 = T4. Add more with e.g. ARCHS="75 80 89".
ARCHS       ?= 75
GENCODE     := $(foreach a,$(ARCHS),-gencode arch=compute_$(a),code=sm_$(a))
NVCCFLAGS   ?= -std=c++17 -O2 -lineinfo --expt-relaxed-constexpr -Xcompiler -Wno-switch-bool
INCLUDES    := -I$(FI_DIR)/include

all: s1_flashinfer

s1_flashinfer: s1_flashinfer.cu
	$(NVCC) $(NVCCFLAGS) $(GENCODE) $(INCLUDES) -o $@ $<

# Compile only (no GPU needed): object file for each arch, to show the headers build.
compile-only: s1_flashinfer.cu
	$(NVCC) $(NVCCFLAGS) $(GENCODE) $(INCLUDES) -c -o s1_flashinfer.o $<

run: s1_flashinfer
	./s1_flashinfer

clean:
	rm -f s1_flashinfer s1_flashinfer.o

.PHONY: all compile-only run clean
