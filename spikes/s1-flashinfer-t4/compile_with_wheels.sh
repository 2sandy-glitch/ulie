#!/usr/bin/env bash
# Compile-only check (P1) with NO GPU, NO Docker and NO system compiler.
# Used because pulling the 4-5 GB nvidia/cuda devel images kept timing out on the home network.
#
# Toolchain, all from PyPI into one cache folder (about 300 MB):
#   - CUDA 13.5 nvcc, cicc, ptxas, headers, cudart (NVIDIA's own pip wheels; CUDA 13 still has sm_75)
#   - clang 22 as the host compiler, from the `ziglang` wheel (zig c++, glibc 2.35 target)
# One header shim: zig ships glibc 2.41+ headers, whose C23 math functions (sinpi, rsqrt, ...)
# clash with CUDA's crt/math_functions.h. The shim turns only those declarations off.
#
# Usage: ./compile_with_wheels.sh            # sm_75 object, then sm_75 linked binary
#        ARCHS="75 80 89" ./compile_with_wheels.sh
# Needs: uv (pip install uv), git, internet. On a GPU machine (e.g. Kaggle) the last step
# really runs the CUDA 13 binary, which answers RK-13 directly.
set -euo pipefail
cd "$(dirname "$0")"
TC="${S1_TOOLCHAIN:-$HOME/.cache/ulie-s1-toolchain}"
ARCHS="${ARCHS:-75}"

if [ ! -x "$TC/venv/bin/python" ]; then
  uv venv -q -p 3.12 "$TC/venv"
fi
uv pip install -q -p "$TC/venv/bin/python" \
  nvidia-cuda-nvcc==13.5.37 nvidia-cuda-crt==13.5.37 nvidia-nvvm==13.5.37 \
  nvidia-cuda-runtime==13.5.37 nvidia-cuda-cccl==13.3.5.0.6 nvidia-cuda-cuobjdump==13.5.37 \
  ziglang==0.17.1

SP="$("$TC/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
CU="$SP/nvidia/cu13"
ZINC="$SP/ziglang/lib/libc/include/generic-glibc"

# Header shim (see top of file).
mkdir -p "$TC/shim/bits" "$TC/hostcc"
cp "$ZINC/bits/libc-header-start.h" "$TC/shim/bits/"
cat >> "$TC/shim/bits/libc-header-start.h" <<'EOF'

/* ULIE S1 shim: hide glibc C23 math functions that clash with CUDA crt/math_functions.h */
#undef __GLIBC_USE_IEC_60559_FUNCS_EXT_C23
#define __GLIBC_USE_IEC_60559_FUNCS_EXT_C23 0
EOF
# nvcc picks the host compiler type from its name, so call the wrappers clang / clang++.
for t in clang:cc clang++:c++; do
  printf '#!/usr/bin/env bash\nexec "%s" -m ziglang %s -target x86_64-linux-gnu.2.35 -I"%s" "$@"\n' \
    "$TC/venv/bin/python" "${t#*:}" "$TC/shim" > "$TC/hostcc/${t%%:*}"
  chmod +x "$TC/hostcc/${t%%:*}"
done

export PATH="$TC/hostcc:$PATH"
NVCC="$CU/bin/nvcc -ccbin clang++ -allow-unsupported-compiler"
bash ./fetch_flashinfer.sh
echo "=== $("$CU/bin/nvcc" --version | tail -2 | head -1)"
echo "=== host: $("$TC/hostcc/clang++" --version | head -1)"
echo "=== compile-only ARCHS=$ARCHS"
time make -s compile-only NVCC="$NVCC" ARCHS="$ARCHS"
ls -l s1_flashinfer.o && rm -f s1_flashinfer.o
echo "=== link ARCHS=$ARCHS (static cudart)"
time make -s s1_flashinfer NVCC="$NVCC" ARCHS="$ARCHS"
echo "=== SASS in the binary:"
"$CU/bin/cuobjdump" --list-elf s1_flashinfer
echo "=== FlashInfer kernels compiled:"
"$CU/bin/cuobjdump" --dump-resource-usage s1_flashinfer 2>/dev/null \
  | grep -oE '(BatchDecodeWithPagedKVCache|BatchPrefillWithPagedKVCache|PersistentVariableLengthMergeStates)Kernel' \
  | sort | uniq -c
echo "=== running it here (no GPU: expect cudaErrorInsufficientDriver, exit 2."
echo "=== On a GPU this is a real CUDA 13 run: exit 0/1 means a CUDA 13 build runs on this driver):"
set +e; LD_LIBRARY_PATH="$CU/lib" ./s1_flashinfer; echo "exit=$?"; set -e
rm -f s1_flashinfer
