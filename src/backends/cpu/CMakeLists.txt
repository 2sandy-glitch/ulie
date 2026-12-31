# ulie::backend_cpu: CPU feature detection, the CPU kernels (scalar references plus AVX2,
# AVX-512 and NEON variants chosen at run time), BLAS or blocked GEMM, dense causal attention (T10).
# Vendor library code (BLAS) is allowed here and only here (D31).

ulie_add_module(backend_cpu SOURCES
  cpu_features.cpp
  cpu_device.cpp
  usable_memory.cpp
  cpu_kernels.cpp
  attention/attention.cpp
  attention/paged_kv.cpp
  attention/paged_kv_int8.cpp
  kernels/embedding/embedding_ref.cpp
  kernels/rms_norm/rms_norm_ref.cpp
  kernels/rms_norm/rms_norm_avx2.cpp
  kernels/rms_norm/rms_norm_avx512.cpp
  kernels/rms_norm/rms_norm_neon.cpp
  kernels/rope/rope_ref.cpp
  kernels/silu_mul/silu_mul_ref.cpp
  kernels/silu_mul/silu_mul_avx2.cpp
  kernels/silu_mul/silu_mul_avx512.cpp
  kernels/silu_mul/silu_mul_neon.cpp
  kernels/add/add_ref.cpp
  kernels/add/add_avx2.cpp
  kernels/add/add_avx512.cpp
  kernels/add/add_neon.cpp
  kernels/softmax/softmax_ref.cpp
  kernels/softmax/softmax_avx2.cpp
  kernels/softmax/softmax_avx512.cpp
  kernels/softmax/softmax_neon.cpp
  kernels/dot_axpy/dot_axpy_ref.cpp
  kernels/dot_axpy/dot_axpy_avx2.cpp
  kernels/dot_axpy/dot_axpy_avx512.cpp
  kernels/dot_axpy/dot_axpy_neon.cpp
  kernels/argmax/argmax_ref.cpp
  kernels/convert/convert_ref.cpp
  gemm/gemm_ref.cpp
  gemm/gemm_blocked.cpp
  gemm/gemm_blas.cpp
  gemm/gemm_q4_ref.cpp
  quant/gguf_dequant.cpp
  DEPENDS ulie::core ulie::ops)
# Other modules include these headers as "backends/cpu/<name>.h".
target_include_directories(ulie_backend_cpu PUBLIC "${PROJECT_SOURCE_DIR}/src")

# BLAS for the GEMM op (ULIE_USE_BLAS, root CMakeLists.txt). Without one, gemm_blocked is used.
# Vendors are tried in order unless BLA_VENDOR is set: OpenBLAS (Linux, Windows via vcpkg or
# conda), Apple Accelerate (macOS), then any BLAS CMake can find. A library is used only if it
# links cblas_sgemm (the reference netlib libblas has no CBLAS symbols).
set(ULIE_BLAS_FOUND_NAME "")
set(_ulie_want_blas ${ULIE_USE_BLAS})
if(_ulie_want_blas AND "thread" IN_LIST ULIE_SANITIZE)
  # OpenBLAS worker threads hand results back through spin-waits ThreadSanitizer cannot see, so
  # every BLAS GEMM is reported as a race (seen with OpenBLAS 0.3.32). ASan builds keep BLAS.
  message(STATUS "ULIE: BLAS is not used under ThreadSanitizer; GEMM uses the blocked kernel")
  set(_ulie_want_blas OFF)
endif()
if(_ulie_want_blas)
  include(CheckCXXSourceCompiles)
  include(CMakePushCheckState)
  if(BLA_VENDOR)
    set(_ulie_blas_vendors "${BLA_VENDOR}")
  else()
    set(_ulie_blas_vendors OpenBLAS Apple All)
  endif()
  foreach(_ulie_vendor IN LISTS _ulie_blas_vendors)
    set(BLA_VENDOR "${_ulie_vendor}")
    unset(BLAS_FOUND)
    unset(BLAS_LIBRARIES)
    find_package(BLAS QUIET)
    if(NOT BLAS_FOUND)
      continue()
    endif()
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
    set(CMAKE_REQUIRED_QUIET ON)
    unset(_ulie_cblas_links CACHE)
    check_cxx_source_compiles([[
      extern "C" void cblas_sgemm(int, int, int, int, int, int, float, const float*, int,
                                  const float*, int, float, float*, int);
      int main() {
        float a = 1.0f, b = 1.0f, c = 0.0f;
        cblas_sgemm(101, 111, 111, 1, 1, 1, 1.0f, &a, 1, &b, 1, 0.0f, &c, 1);
        return c == 1.0f ? 0 : 1;
      }]] _ulie_cblas_links)
    cmake_pop_check_state()
    if(_ulie_cblas_links)
      set(ULIE_BLAS_FOUND_NAME "${_ulie_vendor}")
      set(_ulie_blas_libraries ${BLAS_LIBRARIES})
      break()
    endif()
  endforeach()
  unset(_ulie_cblas_links CACHE)
  unset(BLA_VENDOR)
endif()

if(ULIE_BLAS_FOUND_NAME)
  message(STATUS "ULIE: BLAS for GEMM: ${ULIE_BLAS_FOUND_NAME} (${_ulie_blas_libraries})")
  target_compile_definitions(ulie_backend_cpu PRIVATE ULIE_HAVE_BLAS=1
    "ULIE_BLAS_NAME=\"${ULIE_BLAS_FOUND_NAME}\"")
  target_link_libraries(ulie_backend_cpu PRIVATE ${_ulie_blas_libraries})
elseif(_ulie_want_blas)
  message(STATUS "ULIE: no BLAS with cblas_sgemm found; GEMM uses the built-in blocked kernel. "
                 "Install OpenBLAS (docs/developer-guide/building.md) or set -DULIE_USE_BLAS=OFF.")
  target_compile_definitions(ulie_backend_cpu PRIVATE ULIE_HAVE_BLAS=0)
else()
  if(NOT ULIE_USE_BLAS)
    message(STATUS "ULIE: ULIE_USE_BLAS=OFF; GEMM uses the built-in blocked kernel")
  endif()
  target_compile_definitions(ulie_backend_cpu PRIVATE ULIE_HAVE_BLAS=0)
endif()
