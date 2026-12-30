# ulie::models_gpu: the FP32 Llama-layout forward pass on one GPU (T25). Built only with a GPU
# backend; it calls the vendor-neutral ops of backends/cuda/gpu_ops.h, so the same source serves the
# CUDA and the HIP build (D31).
ulie_add_module(models_gpu SOURCES gpu_llama_model.cpp gpu_memory_check.cpp
  DEPENDS ulie::models_cpu ulie::ops ${ULIE_GPU_BACKEND})
target_include_directories(ulie_models_gpu PUBLIC "${PROJECT_SOURCE_DIR}/src")
