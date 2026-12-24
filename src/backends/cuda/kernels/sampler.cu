// SPDX-License-Identifier: Apache-2.0
// sampler.cu: the GPU sampler (T24), one block per row, one source for CUDA and HIP (D31). It runs
// the CPU chain of sampler/sampler.cpp step for step (FR-D03): mask and logit bias, then greedy
// arg-max, or temperature -> top-k -> top-p -> min-p -> inverse-CDF draw. Instead of sorting, top-k
// and top-p find their cut with a radix select over the logits' bit patterns, and ties are taken
// in ascending id order, as the CPU does. Probabilities are in double, the largest logit
// subtracted first. The draw's uniform number comes from the host (sampler::uniform_double), so
// the random stream is the CPU's own. Checked by tests/unit/backend_gpu/gpu_sampler_test.cpp.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

#include "gpu_compat.h"
#include "gpu_device.h"
#include "gpu_errors.h"
#include "gpu_ops.h"
#include "kernels/sampler_select.cuh"
#include "ops/device.h"
#include "ulie/status.h"
#include "vendor.h"

namespace ulie::gpu {

namespace {

using namespace sampler_detail;  // NOLINT(google-build-using-namespace)

__global__ void sample_kernel(const float* logits, size_t vocab, const SampleRow* rows,
                              const int32_t* bias_ids, const float* bias_values,
                              const uint8_t* allowed, float* work, int32_t* out) {
    __shared__ Shared s;
    const size_t r = blockIdx.x;
    const SampleRow row = rows[r];
    const float* in = logits + r * vocab;
    float* w = work + r * vocab;
    const uint8_t* ok = allowed != nullptr ? allowed + r * vocab : nullptr;

    // 1. Finite check on the raw logits, then the mask (-inf marks a removed id) and the bias.
    unsigned bad = 0;
    for (size_t i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float x = in[i];
        bad += isfinite(x) ? 0U : 1U;
        w[i] = (ok == nullptr || ok[i] != 0) ? x : -INFINITY;
    }
    s.t_count[threadIdx.x] = bad;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned b = 0;
        for (unsigned t = 0; t < blockDim.x; ++t) {
            b += s.t_count[t];
        }
        s.result = b != 0 ? kSampleNonFinite : 0;
        for (int32_t j = row.bias_begin; j < row.bias_end; ++j) {
            const auto id = static_cast<size_t>(bias_ids[j]);
            if (w[id] != -INFINITY) {
                w[id] += bias_values[j];
            }
        }
    }
    __syncthreads();
    if (s.result == kSampleNonFinite) {
        if (threadIdx.x == 0) {
            out[r] = kSampleNonFinite;
        }
        return;
    }
    max_alive(s, w, vocab);
    if (s.n_alive == 0) {
        if (threadIdx.x == 0) {
            out[r] = kSampleNoneAllowed;
        }
        return;
    }

    // 3. Greedy, or temperature -> top-k -> top-p -> min-p -> draw.
    int id = 0;
    if (row.greedy != 0) {
        id = arg_max(s, w, vocab);
    } else {
        for (size_t i = threadIdx.x; i < vocab; i += blockDim.x) {
            if (w[i] != -INFINITY) {
                w[i] /= row.temperature;
            }
        }
        __syncthreads();
        max_alive(s, w, vocab);
        top_k(s, w, vocab, row.top_k);
        max_alive(s, w, vocab);
        top_p(s, w, vocab, row.top_p);
        max_alive(s, w, vocab);
        if (row.min_p > 0.0F) {
            const double cut = static_cast<double>(s.top) + log(static_cast<double>(row.min_p));
            for (size_t i = threadIdx.x; i < vocab; i += blockDim.x) {
                if (w[i] != -INFINITY && static_cast<double>(w[i]) < cut) {
                    w[i] = -INFINITY;
                }
            }
            __syncthreads();
            max_alive(s, w, vocab);
        }
        id = draw(s, w, vocab, row.u);
    }
    if (threadIdx.x == 0) {
        out[r] = id;
    }
}

}  // namespace

Status sample(ops::Device& device, const float* logits, size_t n_rows, size_t vocab,
              const SampleRow* rows, const int32_t* bias_ids, const float* bias_values,
              const uint8_t* allowed, float* work, int32_t* out, ops::Stream& stream) {
    if (n_rows == 0) {
        return {};
    }
    if (vocab == 0 || vocab > 0x7FFFFFFFU) {
        return Status::invalid_argument(device.id() + ": sample: vocab must be in [1, 2^31)");
    }
    if (logits == nullptr || rows == nullptr || work == nullptr || out == nullptr) {
        return Status::invalid_argument(device.id() + ": sample: null buffer");
    }
    if (n_rows > 0x7FFFFFFFU) {
        return Status::invalid_argument(device.id() + ": sample: too many rows");
    }
    const int ordinal = device_ordinal(device);
    if (ordinal < 0) {
        return Status::invalid_argument(device.id() + ": sample needs a GPU device");
    }
    ULIE_RETURN_IF_ERROR(
        to_status(static_cast<cudaError_t>(use_device(ordinal)), device.id() + ": cudaSetDevice"));
    sample_kernel<<<static_cast<unsigned>(n_rows), kBlock, 0,
                    static_cast<cudaStream_t>(stream.native_handle())>>>(
        logits, vocab, rows, bias_ids, bias_values, allowed, work, out);
    return to_status(cudaGetLastError(), device.id() + ": sample launch");
}

}  // namespace ulie::gpu
