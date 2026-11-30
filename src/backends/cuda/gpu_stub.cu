// SPDX-License-Identifier: Apache-2.0
// gpu_stub.cu: one trivial kernel that proves the CUDA and HIP toolchains build this tree (T01).
// The CUDA backend compiles it as CUDA; the HIP backend compiles the same file as HIP.

#include "gpu_stub.h"
#include "vendor.h"

namespace ulie::gpu {

namespace {

// One thread writes the compile-time warp size, so the kernel uses ULIE_WARP on the device.
__global__ void stub_kernel(int* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out = ULIE_WARP;
    }
}

}  // namespace

int stub_launch() {
    int* device_value = nullptr;
    if (cudaMalloc(&device_value, sizeof(int)) != cudaSuccess) {
        return 1;
    }
    stub_kernel<<<1, ULIE_WARP>>>(device_value);
    int host_value = 0;
    cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess) {
        status = cudaMemcpy(&host_value, device_value, sizeof(int), cudaMemcpyDeviceToHost);
    }
    static_cast<void>(cudaFree(device_value));
    return (status == cudaSuccess && host_value > 0) ? 0 : 1;
}

const char* backend_name() {
    return ULIE_BACKEND_NAME;
}

}  // namespace ulie::gpu
