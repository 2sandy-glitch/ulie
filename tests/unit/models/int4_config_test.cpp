// SPDX-License-Identifier: Apache-2.0
// int4_config_test.cpp: quantization_config of GPTQ and AWQ checkpoints: real samples, aliases,
// and refusal of every layout that is not built (T46).

#include "models/int4_config.h"

#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "models/int4_config_reader.h"
#include "ulie/status.h"

namespace {

using nlohmann::json;
using ulie::ErrorCode;
using ulie::models::Int4Config;
using ulie::models::Int4Format;
using ulie::models::read_int4_config;

// As in the official Qwen2.5-0.5B-Instruct-GPTQ-Int4 (some empty keys left out).
json gptq() {
    return json::parse(R"({"batch_size": 1, "bits": 4, "block_name_to_quantize": null,
        "damp_percent": 0.01, "dataset": null, "desc_act": false, "exllama_config": {"version": 1},
        "group_size": 128, "modules_in_block_to_quantize": null, "quant_method": "gptq",
        "sym": true, "true_sequential": true, "use_exllama": true})");
}

// As in the official Qwen3-4B-AWQ.
json awq() {
    return json::parse(R"({"bits": 4, "group_size": 128, "modules_to_not_convert": null,
        "quant_method": "awq", "version": "gemm", "zero_point": true})");
}

json with(json base, std::string_view key, json value) {
    base[std::string(key)] = std::move(value);
    return base;
}

json without(json base, std::string_view key) {
    base.erase(std::string(key));
    return base;
}

Int4Config read_ok(const json& j) {
    const auto c = read_int4_config(j);
    EXPECT_TRUE(c.ok()) << j.dump() << "\n" << c.status().to_string();
    return c.ok() ? *c : Int4Config{};
}

void expect_error(const json& j, ErrorCode code, const std::vector<std::string>& needles) {
    const auto c = read_int4_config(j);
    ASSERT_FALSE(c.ok()) << "accepted: " << j.dump();
    EXPECT_EQ(c.status().code(), code) << j.dump() << "\n" << c.status().to_string();
    for (const std::string& n : needles) {
        EXPECT_NE(c.status().message().find(n), std::string_view::npos)
            << "missing \"" << n << "\" in: " << c.status().to_string();
    }
}

TEST(Int4Config, ReadsTheOfficialGptqSettings) {
    const Int4Config c = read_ok(gptq());
    EXPECT_EQ(c.format, Int4Format::kGptqV1);
    EXPECT_EQ(c.group_size, 128);
    EXPECT_TRUE(c.symmetric);
    EXPECT_TRUE(c.natural_order);
}

TEST(Int4Config, ReadsTheOfficialAwqSettings) {
    const Int4Config c = read_ok(awq());
    EXPECT_EQ(c.format, Int4Format::kAwqGemm);
    EXPECT_EQ(c.group_size, 128);
    EXPECT_FALSE(c.symmetric);
}

TEST(Int4Config, ReadsActOrderZeroPointsAndFormatVersion) {
    EXPECT_FALSE(read_ok(with(gptq(), "desc_act", true)).natural_order);
    // Not stated: the file's own group index decides.
    EXPECT_FALSE(read_ok(without(gptq(), "desc_act")).natural_order);
    EXPECT_FALSE(read_ok(with(gptq(), "sym", false)).symmetric);
    EXPECT_FALSE(read_ok(without(gptq(), "sym")).symmetric);
    EXPECT_EQ(read_ok(with(gptq(), "group_size", -1)).group_size, 0);
    EXPECT_EQ(read_ok(with(awq(), "group_size", -1)).group_size, 0);
    for (const char* key : {"checkpoint_format", "format"}) {
        EXPECT_EQ(read_ok(with(gptq(), key, "gptq")).format, Int4Format::kGptqV1);
        EXPECT_EQ(read_ok(with(gptq(), key, "gptq_v2")).format, Int4Format::kGptqV2);
        EXPECT_EQ(read_ok(with(without(awq(), "version"), key, "gemm")).format,
                  Int4Format::kAwqGemm);
    }
    // AutoAWQ writes the name in either case and uses short names in its own config file.
    EXPECT_EQ(read_ok(with(awq(), "version", "GEMM")).format, Int4Format::kAwqGemm);
    const json short_names =
        with(with(without(without(awq(), "bits"), "group_size"), "w_bit", 4), "q_group_size", 64);
    EXPECT_EQ(read_ok(short_names).group_size, 64);
    // Empty overrides change nothing.
    EXPECT_EQ(read_ok(with(gptq(), "dynamic", json::object())).group_size, 128);
    EXPECT_EQ(read_ok(with(gptq(), "lm_head", false)).group_size, 128);
}

TEST(Int4Config, RefusesOtherMethodsAndBitWidths) {
    expect_error(with(gptq(), "quant_method", "bitsandbytes"), ErrorCode::kUnsupported,
                 {"quant_method", "bitsandbytes", "gptq, awq"});
    expect_error(with(gptq(), "method", "qqq"), ErrorCode::kUnsupported, {"method", "qqq"});
    for (const int bits : {2, 3, 8, 0, -4}) {
        expect_error(with(gptq(), "bits", bits), ErrorCode::kUnsupported,
                     {"bits", std::to_string(bits), "4"});
        expect_error(with(awq(), "bits", bits), ErrorCode::kUnsupported, {"bits"});
    }
}

TEST(Int4Config, RefusesPackingThatIsNotBuilt) {
    for (const char* version : {"gemv", "gemv_fast", "llm-awq", "marlin", "exllama"}) {
        expect_error(with(awq(), "version", version), ErrorCode::kUnsupported,
                     {"version", version, "gemm"});
    }
    for (const char* format : {"marlin", "gptq_p", "gemm", "bitblas"}) {
        expect_error(with(gptq(), "checkpoint_format", format), ErrorCode::kUnsupported,
                     {"checkpoint_format", format});
    }
    expect_error(with(gptq(), "is_marlin_format", true), ErrorCode::kUnsupported,
                 {"is_marlin_format"});
    expect_error(with(gptq(), "lm_head", true), ErrorCode::kUnsupported, {"lm_head"});
    expect_error(with(gptq(), "dynamic", json{{"-:.*mlp.*", json::object()}}),
                 ErrorCode::kUnsupported, {"dynamic"});
    expect_error(with(gptq(), "rotation", "hadamard"), ErrorCode::kUnsupported, {"rotation"});
    expect_error(with(gptq(), "activation", "w4afp8"), ErrorCode::kUnsupported, {"activation"});
    expect_error(with(gptq(), "adapter", json{{"rank", 8}}), ErrorCode::kUnsupported, {"adapter"});
    expect_error(with(awq(), "zero_point", false), ErrorCode::kUnsupported, {"zero_point"});
}

TEST(Int4Config, RefusesMissingOrBadFields) {
    expect_error(json::array(), ErrorCode::kParseError, {"quantization_config", "object"});
    expect_error(without(gptq(), "quant_method"), ErrorCode::kParseError,
                 {"quant_method", "missing"});
    expect_error(without(gptq(), "bits"), ErrorCode::kParseError, {"bits", "missing"});
    expect_error(without(awq(), "group_size"), ErrorCode::kParseError, {"group_size", "missing"});
    // Nothing says which of AWQ's layouts the file uses.
    expect_error(without(awq(), "version"), ErrorCode::kParseError, {"version", "missing"});
    expect_error(with(gptq(), "bits", "4"), ErrorCode::kParseError, {"bits", "integer"});
    expect_error(with(gptq(), "desc_act", 1), ErrorCode::kParseError, {"desc_act"});
    expect_error(with(gptq(), "sym", "yes"), ErrorCode::kParseError, {"sym"});
    for (const int size : {0, -2, -128}) {
        expect_error(with(gptq(), "group_size", size), ErrorCode::kOutOfRange,
                     {"group_size", std::to_string(size)});
    }
}

TEST(Int4Config, RefusesTwoNamesThatDisagree) {
    expect_error(with(awq(), "w_bit", 8), ErrorCode::kParseError, {"bits", "w_bit"});
    expect_error(with(awq(), "q_group_size", 64), ErrorCode::kParseError,
                 {"group_size", "q_group_size"});
    expect_error(with(with(gptq(), "checkpoint_format", "gptq"), "format", "gptq_v2"),
                 ErrorCode::kParseError, {"checkpoint_format", "format"});
    EXPECT_EQ(read_ok(with(awq(), "q_group_size", 128)).group_size, 128);
}

}  // namespace
