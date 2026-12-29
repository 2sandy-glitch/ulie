// SPDX-License-Identifier: Apache-2.0
// int4_weights.cpp: unpacks GPTQ and AWQ INT4 tensors and turns them into FP32.

#include "int4_weights.h"

#include "ulie/status.h"

namespace ulie::models {

Result<std::vector<Int4TensorShape>> int4_tensor_shapes(const Int4Config& /*config*/,
                                                        std::string_view /*module*/,
                                                        std::size_t /*rows*/,
                                                        std::size_t /*cols*/) {
    return Status::internal("not built yet");
}

Result<Int4Weights> unpack_int4(const Int4Config& /*config*/,
                                const loader::WeightSource& /*source*/, std::string_view /*module*/,
                                std::size_t /*rows*/, std::size_t /*cols*/) {
    return Status::internal("not built yet");
}

Status dequantize_int4(const Int4Weights& /*weights*/, std::span<float> /*out*/) {
    return Status::internal("not built yet");
}

}  // namespace ulie::models
