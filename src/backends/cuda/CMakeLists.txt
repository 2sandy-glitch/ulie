# ulie::backend_cuda: the CUDA build of the GPU sources: the T01 stub kernel, the device layer
# (T19, T20), the ops (GEMM with the run-time vendor BLAS, T21), the kernels (T22, T23).
ulie_add_module(backend_cuda
  SOURCES gpu_stub.cu gpu_device.cu blas_loader.cu gpu_gemm.cu kernels/basic_ops.cu
          kernels/paged_attention.cu kernels/sampler.cu
  DEPENDS ulie::core ulie::ops)
target_include_directories(ulie_backend_cuda PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(ulie_backend_cuda PUBLIC ULIE_WITH_CUDA=1)
# dlopen for the vendor BLAS (RFC-0003); empty on Windows and on glibc 2.34+ where it is in libc.
target_link_libraries(ulie_backend_cuda PRIVATE ${CMAKE_DL_LIBS})
