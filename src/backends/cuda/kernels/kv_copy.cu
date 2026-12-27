// SPDX-License-Identifier: Apache-2.0
// kv_copy.cu: the copy-on-write block copy of the paged KV cache (ST3): one block's keys and values
// inside one layer, as device-to-device copies on the step's stream. Copies bytes, so FP32 and int8
// KV (ST2) both work.

#include <array>
#include <cstddef>
#include <cstdint>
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
    if (!kv.has_storage()) {
        return Status::invalid_argument(device.id() + ": paged_kv_copy_block: null KV storage");
    }
    const size_t rows = kv.block_size * kv.kv_heads;
    const size_t numbers = rows * kv.head_dim;

    struct Part {
        void* base;
        size_t bytes;  // of one block
    };

    const bool int8 = kv.v8 != nullptr;
    const std::array<Part, 3> parts{{
        {int8 ? static_cast<void*>(kv.k16) : kv.k,
         numbers * (int8 ? sizeof(uint16_t) : sizeof(float))},
        {int8 ? static_cast<void*>(kv.v8) : kv.v,
         numbers * (int8 ? sizeof(int8_t) : sizeof(float))},
        {kv.v_scale, int8 ? rows * sizeof(float) : 0},
    }};
    auto* s = static_cast<cudaStream_t>(stream.native_handle());
    for (const Part& p : parts) {
        if (p.bytes == 0) {
            continue;
        }
        auto* base = static_cast<char*>(p.base);
        ULIE_RETURN_IF_ERROR(
            to_status(cudaMemcpyAsync(base + (dst * p.bytes), base + (src * p.bytes), p.bytes,
                                      cudaMemcpyDeviceToDevice, s),
                      device.id() + ": KV block copy"));
    }
    return {};
}

}  // namespace ulie::gpu
