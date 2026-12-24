// SPDX-License-Identifier: Apache-2.0
// kv_copy.cu: the copy-on-write block copy of the paged KV cache (ST3): one block's keys and values
// inside one layer, as device-to-device copies on the step's stream.

#include <cstddef>
#include <string>

#include "gpu_device.h"
#include "gpu_errors.h"
#include "gpu_ops.h"
#include "ops/device.h"
#include "ulie/status.h"
#include "vendor.h"

namespace ulie::gpu {

Status paged_kv_copy_block(ops::Device& device, const PagedKvView& kv, size_t src, size_t dst,
                           ops::Stream& stream) {
    const int ordinal = device_ordinal(device);
    if (ordinal < 0) {
        return Status::invalid_argument(device.id() + ": paged_kv_copy_block needs a GPU device");
    }
    if (src >= kv.num_blocks || dst >= kv.num_blocks) {
        return Status::out_of_range(device.id() + ": paged_kv_copy_block: block outside the pool");
    }
    ULIE_RETURN_IF_ERROR(to_status(cudaSetDevice(ordinal), device.id() + ": cudaSetDevice"));
    const size_t floats = kv.block_size * kv.kv_heads * kv.head_dim;
    auto* s = static_cast<cudaStream_t>(stream.native_handle());
    for (float* base : {kv.k, kv.v}) {
        ULIE_RETURN_IF_ERROR(
            to_status(cudaMemcpyAsync(base + (dst * floats), base + (src * floats),
                                      floats * sizeof(float), cudaMemcpyDeviceToDevice, s),
                      device.id() + ": KV block copy"));
    }
    return {};
}

}  // namespace ulie::gpu
