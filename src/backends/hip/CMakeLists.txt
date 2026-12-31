# ulie::backend_hip: the HIP build of the same GPU sources that live in src/backends/cuda/.
# Source properties are per directory, so marking the file HIP here does not change the CUDA
# target (llama.cpp's ggml-hip does the same).
set(ulie_gpu_dir "${PROJECT_SOURCE_DIR}/src/backends/cuda")
set(ulie_hip_sources "${ulie_gpu_dir}/gpu_stub.cu" "${ulie_gpu_dir}/gpu_device.cu"
  "${ulie_gpu_dir}/gpu_graph.cu"
  "${ulie_gpu_dir}/blas/blas_loader.cu" "${ulie_gpu_dir}/blas/gpu_gemm.cu"
  "${ulie_gpu_dir}/blas/gpu_gemm_w16.cu" "${ulie_gpu_dir}/kernels/weights16.cu"
  "${ulie_gpu_dir}/kernels/weights_q8.cu"
  "${ulie_gpu_dir}/kernels/weights_q4.cu"
  "${ulie_gpu_dir}/kernels/weights_q4_tensor_core.cu"
  "${ulie_gpu_dir}/kernels/basic_ops.cu"
  "${ulie_gpu_dir}/kernels/paged_attention.cu"
  "${ulie_gpu_dir}/kernels/kv_copy.cu"
  "${ulie_gpu_dir}/kernels/sampler.cu")
set_source_files_properties(${ulie_hip_sources} PROPERTIES LANGUAGE HIP)

ulie_add_module(backend_hip SOURCES ${ulie_hip_sources} DEPENDS ulie::core ulie::ops)
target_include_directories(ulie_backend_hip PUBLIC "${ulie_gpu_dir}")
target_compile_definitions(ulie_backend_hip
  PUBLIC ULIE_WITH_HIP=1
  PRIVATE ULIE_USE_HIP=1)
target_link_libraries(ulie_backend_hip PUBLIC hip::host)
target_link_libraries(ulie_backend_hip PRIVATE ${CMAKE_DL_LIBS})  # dlopen for hipBLAS (RFC-0003)
# T26: ROCm clang prints VGPRs, SGPRs, spills, scratch, LDS and occupancy per kernel as remarks;
# scripts/gpu_resource_report.py reads them from the build log.
if(ULIE_GPU_RESOURCE_REMARKS)
  target_compile_options(ulie_backend_hip PRIVATE
    "$<$<COMPILE_LANGUAGE:HIP>:-Rpass-analysis=kernel-resource-usage>")
endif()
