# ulie::backend_cuda: the CUDA build of the GPU sources. T01 holds one stub kernel.
ulie_add_module(backend_cuda SOURCES gpu_stub.cu)
target_include_directories(ulie_backend_cuda PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(ulie_backend_cuda PUBLIC ULIE_WITH_CUDA=1)
