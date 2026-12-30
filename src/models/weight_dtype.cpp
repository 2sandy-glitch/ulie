// SPDX-License-Identifier: Apache-2.0
// weight_dtype.cpp: parsing and resolving the GPU weight storage type (#59, ST8).

#include "weight_dtype.h"

#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>

#include "ulie/dtype.h"
#include "ulie/status.h"

namespace ulie::models {

Result<WeightDtypeRequest> parse_weight_dtype(std::string_view text) {
    std::string t(text);
    std::transform(t.begin(), t.end(), t.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (t == "auto") {
        return WeightDtypeRequest::kAuto;
    }
    if (t == "f32" || t == "float32" || t == "fp32") {
        return WeightDtypeRequest::kF32;
    }
    if (t == "bf16" || t == "bfloat16") {
        return WeightDtypeRequest::kBF16;
    }
    if (t == "f16" || t == "float16" || t == "fp16") {
        return WeightDtypeRequest::kF16;
    }
    if (t == "int8" || t == "i8") {
        return WeightDtypeRequest::kInt8;
    }
    if (t == "int4" || t == "i4") {
        return WeightDtypeRequest::kInt4;
    }
    return Status::invalid_argument("weight dtype '" + std::string(text) +
                                    "' is not one of auto, f32, bf16, f16, int8, int4");
}

std::string_view weight_dtype_request_name(WeightDtypeRequest request) noexcept {
    switch (request) {
        case WeightDtypeRequest::kAuto:
            return "auto";
        case WeightDtypeRequest::kF32:
            return "f32";
        case WeightDtypeRequest::kBF16:
            return "bf16";
        case WeightDtypeRequest::kF16:
            return "f16";
        case WeightDtypeRequest::kInt8:
            return "int8";
        case WeightDtypeRequest::kInt4:
            return "int4";
    }
    return "auto";
}

Status check_weight_dtype(WeightDtypeRequest request, bool int4_checkpoint) {
    if (int4_checkpoint && request != WeightDtypeRequest::kAuto &&
        request != WeightDtypeRequest::kInt4) {
        return Status::invalid_argument(
            "weight dtype " + std::string(weight_dtype_request_name(request)) +
            ": the checkpoint holds INT4 weights (GPTQ or AWQ), which a GPU keeps as they are; use "
            "auto or int4");
    }
    if (!int4_checkpoint && request == WeightDtypeRequest::kInt4) {
        return Status::invalid_argument(
            "weight dtype int4: the checkpoint does not hold INT4 weights, and ULIE does not make "
            "them; use a GPTQ or AWQ checkpoint, or int8, which is made at load time");
    }
    return {};
}

WeightDtypeChoice resolve_weight_dtype(WeightDtypeRequest request, bool device_bf16,
                                       bool device_fp16) {
    switch (request) {
        case WeightDtypeRequest::kF32:
            return {.dtype = DType::kF32, .reason = "forced by config"};
        case WeightDtypeRequest::kBF16:
            return {.dtype = DType::kBF16,
                    .reason = device_bf16 ? "forced by config"
                                          : "forced by config; device lacks bf16 maths, so the "
                                            "generic kernel runs it"};
        case WeightDtypeRequest::kF16:
            return {.dtype = DType::kF16,
                    .reason = device_fp16 ? "forced by config"
                                          : "forced by config; device lacks fp16 maths, so the "
                                            "generic kernel runs it"};
        case WeightDtypeRequest::kInt8:
            return {.dtype = DType::kI8, .reason = "forced by config"};
        case WeightDtypeRequest::kInt4:
            return {.dtype = DType::kI4, .reason = "the checkpoint holds INT4 weights"};
        case WeightDtypeRequest::kAuto:
            break;
    }
    if (device_bf16) {
        return {.dtype = DType::kBF16, .reason = "device has bf16 maths"};
    }
    if (device_fp16) {
        return {.dtype = DType::kF16, .reason = "device lacks bf16 maths; has fp16"};
    }
    return {.dtype = DType::kF32, .reason = "device lacks bf16 and fp16 maths"};
}

}  // namespace ulie::models
