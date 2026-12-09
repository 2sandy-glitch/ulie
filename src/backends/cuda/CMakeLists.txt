# ulie::backend_cuda: the CUDA build of the GPU sources: the T01 stub kernel and the device layer
# (GpuDevice, discovery and caps, T19).
ulie_add_module(backend_cuda SOURCES gpu_stub.cu gpu_device.cu blas_loader.cu DEPENDS ulie::core ulie::ops)
target_include_directories(ulie_backend_cuda PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(ulie_backend_cuda PUBLIC ULIE_WITH_CUDA=1)
# dlopen for the vendor BLAS (RFC-0003); empty on Windows and on glibc 2.34+ where it is in libc.
target_link_libraries(ulie_backend_cuda PRIVATE ${CMAKE_DL_LIBS})
