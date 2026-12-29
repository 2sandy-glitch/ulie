// SPDX-License-Identifier: Apache-2.0
// models/weight_dtype.h: how a model's weights are stored on a GPU (#59, ST8). "auto" picks the
// smallest format the device computes with natively; f32 stays the reference. Activations, norms,
// biases and the KV cache are FP32 in every case. Pure logic, so it is tested on the CPU.
#pragma once

#include <string>
#include <string_view>

#include "ulie/dtype.h"
#include "ulie/status.h"

namespace ulie::models {

enum class WeightDtypeRequest { kAuto, kF32, kBF16, kF16, kInt8 };

// "auto", "f32", "bf16", "f16", "int8" (case-insensitive; also "float32", "bfloat16", "float16",
// "i8").
// kInvalidArgument for anything else, with the accepted values in the message.
Result<WeightDtypeRequest> parse_weight_dtype(std::string_view text);

// "auto", "f32", "bf16", "f16" or "int8".
std::string_view weight_dtype_request_name(WeightDtypeRequest request) noexcept;

struct WeightDtypeChoice {
    DType dtype = DType::kF32;
    std::string reason;  // one short sentence for the log
};

// The storage type for `request` on a device with (or without) native BF16 and FP16 maths.
// auto: bf16 when the device has BF16 maths, else f16 when it has FP16 maths, else f32. A forced
// 16-bit type is always honoured: without native maths it runs on the generic kernel, which only
// widens bits. int8 (T39) is lossy, so auto never picks it: the layer projections are quantised at
// load time and the embedding and LM head stay in 16 bits.
WeightDtypeChoice resolve_weight_dtype(WeightDtypeRequest request, bool device_bf16,
                                       bool device_fp16);

}  // namespace ulie::models
