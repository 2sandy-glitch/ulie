// SPDX-License-Identifier: Apache-2.0
// weight_dtype_test.cpp: parsing and resolving the GPU weight storage type (#59, ST8).

#include "models/weight_dtype.h"

#include <string>

#include <gtest/gtest.h>

#include "ulie/dtype.h"

namespace {

using ulie::DType;
using ulie::models::check_weight_dtype;
using ulie::models::parse_weight_dtype;
using ulie::models::resolve_weight_dtype;
using ulie::models::WeightDtypeRequest;

TEST(WeightDtype, ParsesEveryNameAndRefusesOthers) {
    EXPECT_EQ(*parse_weight_dtype("auto"), WeightDtypeRequest::kAuto);
    EXPECT_EQ(*parse_weight_dtype("F32"), WeightDtypeRequest::kF32);
    EXPECT_EQ(*parse_weight_dtype("float32"), WeightDtypeRequest::kF32);
    EXPECT_EQ(*parse_weight_dtype("bf16"), WeightDtypeRequest::kBF16);
    EXPECT_EQ(*parse_weight_dtype("BFloat16"), WeightDtypeRequest::kBF16);
    EXPECT_EQ(*parse_weight_dtype("f16"), WeightDtypeRequest::kF16);
    EXPECT_EQ(*parse_weight_dtype("fp16"), WeightDtypeRequest::kF16);
    EXPECT_EQ(*parse_weight_dtype("INT8"), WeightDtypeRequest::kInt8);
    EXPECT_EQ(*parse_weight_dtype("i8"), WeightDtypeRequest::kInt8);
    EXPECT_EQ(*parse_weight_dtype("int4"), WeightDtypeRequest::kInt4);
    EXPECT_EQ(*parse_weight_dtype("I4"), WeightDtypeRequest::kInt4);
    for (const char* bad : {"", "int2", "bf 16", "q4_k"}) {
        const auto r = parse_weight_dtype(bad);
        ASSERT_FALSE(r.ok()) << bad;
        EXPECT_EQ(r.status().code(), ulie::ErrorCode::kInvalidArgument);
        EXPECT_NE(std::string(r.status().message()).find("auto, f32, bf16, f16, int8, int4"),
                  std::string::npos);
    }
}

TEST(WeightDtype, AutoPicksTheSmallestNativeFormat) {
    EXPECT_EQ(resolve_weight_dtype(WeightDtypeRequest::kAuto, true, true).dtype, DType::kBF16);
    EXPECT_EQ(resolve_weight_dtype(WeightDtypeRequest::kAuto, false, true).dtype, DType::kF16);
    EXPECT_EQ(resolve_weight_dtype(WeightDtypeRequest::kAuto, false, false).dtype, DType::kF32);
}

TEST(WeightDtype, ForcedTypesAreHonouredWithAReason) {
    for (const bool bf16 : {false, true}) {
        for (const bool fp16 : {false, true}) {
            EXPECT_EQ(resolve_weight_dtype(WeightDtypeRequest::kF32, bf16, fp16).dtype,
                      DType::kF32);
            EXPECT_EQ(resolve_weight_dtype(WeightDtypeRequest::kBF16, bf16, fp16).dtype,
                      DType::kBF16);
            EXPECT_EQ(resolve_weight_dtype(WeightDtypeRequest::kF16, bf16, fp16).dtype,
                      DType::kF16);
            EXPECT_EQ(resolve_weight_dtype(WeightDtypeRequest::kInt8, bf16, fp16).dtype,
                      DType::kI8);
        }
    }
    EXPECT_NE(resolve_weight_dtype(WeightDtypeRequest::kBF16, false, true).reason.find("generic"),
              std::string::npos);
}

// A GPTQ or AWQ checkpoint stays in INT4 on every device; nothing else becomes INT4.
TEST(WeightDtype, Int4IsForInt4CheckpointsOnly) {
    for (const WeightDtypeRequest request :
         {WeightDtypeRequest::kAuto, WeightDtypeRequest::kF32, WeightDtypeRequest::kBF16,
          WeightDtypeRequest::kF16, WeightDtypeRequest::kInt8, WeightDtypeRequest::kInt4}) {
        const std::string name(ulie::models::weight_dtype_request_name(request));
        SCOPED_TRACE(name);
        const bool int4 = request == WeightDtypeRequest::kInt4;
        const ulie::Status plain = check_weight_dtype(request, /*int4_checkpoint=*/false);
        EXPECT_EQ(plain.ok(), !int4);
        const ulie::Status packed = check_weight_dtype(request, /*int4_checkpoint=*/true);
        EXPECT_EQ(packed.ok(), int4 || request == WeightDtypeRequest::kAuto);
        for (const ulie::Status& s : {plain, packed}) {
            if (!s.ok()) {
                EXPECT_EQ(s.code(), ulie::ErrorCode::kInvalidArgument);
                EXPECT_NE(std::string(s.message()).find(name), std::string::npos) << s.message();
            }
        }
    }
    EXPECT_EQ(resolve_weight_dtype(WeightDtypeRequest::kInt4, false, false).dtype, DType::kI4);
}

}  // namespace
