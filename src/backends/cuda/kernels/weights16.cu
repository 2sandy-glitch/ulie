// SPDX-License-Identifier: Apache-2.0
// weights16.cu: kernels that read 16-bit weights (#59, ST8) and are not GEMMs: the embedding
// lookup from a BF16 or FP16 table. The output stays FP32, like every activation in ULIE.

#include <cstddef>
#include <cstdint>
#include <string>

#include "gpu_device.h"
#include "gpu_errors.h"
#include "gpu_ops.h"
#include "kernels/half_bits.cuh"
#include "ops/device.h"
#include "ulie/dtype.h"
#include "ulie/status.h"
#include "vendor.h"

namespace ulie::gpu {

namespace {

constexpr int kBlock = 256;  // a multiple of every warp size (32, 64)

// One block per token, as the FP32 embedding kernel: an id outside [0, vocab) gives a zero row
// and increments *bad_ids (when not null).
template <bool kBf16>
__global__ void embedding_w16_kernel(const uint16_t* table, size_t vocab, size_t dim,
                                     const int32_t* ids, float* out, unsigned* bad_ids) {
    const size_t t = blockIdx.x;
    const int32_t id = ids[t];
    const bool ok = id >= 0 && static_cast<size_t>(id) < vocab;
    if (!ok && threadIdx.x == 0 && bad_ids != nullptr) {
        atomicAdd(bad_ids, 1U);
    }
    const uint16_t* row = ok ? table + static_cast<size_t>(id) * dim : nullptr;
    float* dst = out + t * dim;
    for (size_t i = threadIdx.x; i < dim; i += blockDim.x) {
        dst[i] = ok ? w16_to_f32<kBf16>(row[i]) : 0.0F;
    }
}

}  // namespace

Status embedding_w16(ops::Device& device, const uint16_t* table, DType w_dtype, size_t vocab,
                     size_t dim, const int32_t* ids, size_t n_ids, float* out, unsigned* bad_ids,
                     ops::Stream& stream) {
    const int ordinal = device_ordinal(device);
    if (ordinal < 0) {
        return Status::invalid_argument(device.id() + ": embedding_w16 needs a GPU device");
    }
    if (w_dtype != DType::kBF16 && w_dtype != DType::kF16) {
        return Status::invalid_argument(device.id() + ": embedding_w16 table must be bf16 or f16");
    }
    ULIE_RETURN_IF_ERROR(
        to_status(static_cast<cudaError_t>(use_device(ordinal)), device.id() + ": cudaSetDevice"));
    if (n_ids == 0 || dim == 0) {
        return {};
    }
    auto* s = static_cast<cudaStream_t>(stream.native_handle());
    if (w_dtype == DType::kBF16) {
        embedding_w16_kernel<true>
            <<<static_cast<unsigned>(n_ids), kBlock, 0, s>>>(table, vocab, dim, ids, out, bad_ids);
    } else {
        embedding_w16_kernel<false>
            <<<static_cast<unsigned>(n_ids), kBlock, 0, s>>>(table, vocab, dim, ids, out, bad_ids);
    }
    return to_status(cudaGetLastError(), device.id() + ": embedding_w16 launch");
}

}  // namespace ulie::gpu
