// SPDX-License-Identifier: Apache-2.0
// safetensors_parser_test.cpp: the strict header parser on valid files and a malformed corpus.

#include "safetensors/safetensors_parser.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "loader_test_util.h"
#include "ulie/dtype.h"
#include "ulie/status.h"

namespace {

using ulie::DType;
using ulie::ErrorCode;
using ulie::loader::detail::kMaxHeaderBytes;
using ulie::loader::detail::parse_safetensors;
using ulie::loader::testing::Bytes;
using ulie::loader::testing::pattern;
using ulie::loader::testing::raw_file;
using ulie::loader::testing::st_file;
using ulie::loader::testing::valid_file;

TEST(SafetensorsParser, ValidFileWithMetadata) {
    const Bytes file = valid_file({{"b.weight", "BF16", {2, 3}, 12}, {"a.bias", "F32", {3}, 12}},
                                  R"({"format":"pt"})");
    const auto header = parse_safetensors(file);
    ASSERT_TRUE(header.ok()) << header.status().to_string();
    ASSERT_EQ(header->tensors.size(), 2U);
    // Sorted by name, whatever the header order.
    EXPECT_EQ(header->tensors[0].name, "a.bias");
    EXPECT_EQ(header->tensors[0].dtype, DType::kF32);
    EXPECT_EQ(header->tensors[0].shape, (std::vector<int64_t>{3}));
    EXPECT_EQ(header->tensors[0].nbytes, 12U);
    EXPECT_EQ(header->tensors[1].name, "b.weight");
    EXPECT_EQ(header->tensors[1].dtype, DType::kBF16);
    EXPECT_EQ(header->tensors[1].shape, (std::vector<int64_t>{2, 3}));
    // Offsets are absolute: 8-byte length + header, then b.weight first, a.bias after it.
    const uint64_t data_start = 8 + header->header_bytes;
    EXPECT_EQ(header->header_bytes % 8, 0U);
    EXPECT_EQ(header->tensors[1].offset, data_start);
    EXPECT_EQ(header->tensors[0].offset, data_start + 12);
    ASSERT_EQ(header->metadata.size(), 1U);
    EXPECT_EQ(header->metadata.at("format"), "pt");
}

TEST(SafetensorsParser, EveryAllowedDtype) {
    const Bytes file = valid_file({{"f32", "F32", {1}, 4},
                                   {"f16", "F16", {1}, 2},
                                   {"bf16", "BF16", {1}, 2},
                                   {"i32", "I32", {1}, 4},
                                   {"i8", "I8", {1}, 1}});
    const auto header = parse_safetensors(file);
    ASSERT_TRUE(header.ok()) << header.status().to_string();
    EXPECT_EQ(header->tensors.size(), 5U);
}

TEST(SafetensorsParser, EmptyHeaderAndNoData) {
    const auto header = parse_safetensors(st_file("{}"));
    ASSERT_TRUE(header.ok()) << header.status().to_string();
    EXPECT_TRUE(header->tensors.empty());
}

TEST(SafetensorsParser, ScalarAndZeroSizeTensors) {
    const Bytes file = valid_file(
        {{"scalar", "F32", {}, 4}, {"empty", "F16", {0, 5}, 0}, {"after", "I8", {2}, 2}});
    const auto header = parse_safetensors(file);
    ASSERT_TRUE(header.ok()) << header.status().to_string();
    ASSERT_EQ(header->tensors.size(), 3U);
    EXPECT_TRUE(header->tensors[2].shape.empty());  // "scalar" sorts last
    EXPECT_EQ(header->tensors[2].nbytes, 4U);
    EXPECT_EQ(header->tensors[1].nbytes, 0U);  // "empty"
}

// Whitespace inside and after the JSON is allowed (writers pad with spaces); before it is not.
TEST(SafetensorsParser, WhitespaceInsideAndAfterJsonIsAllowed) {
    const std::string h =
        R"({ "x" : { "dtype" : "I8", "shape" : [ 2 ], "data_offsets" : [ 0, 2 ] } }   )";
    EXPECT_TRUE(parse_safetensors(st_file(h, pattern(2))).ok());
}

// ---- Malformed corpus: every case is refused with a specific message --------------------------

struct BadCase {
    const char* label;
    Bytes file;
    ErrorCode code;
    const char* message;  // substring the error must contain
};

std::string one_tensor(std::string_view body) {
    return std::string(R"({"t":{)") + std::string(body) + "}}";
}

// One long table of data, so the function-size lint does not apply.
// NOLINTNEXTLINE(readability-function-size)
std::vector<BadCase> malformed_corpus() {
    const std::string ok_body = R"("dtype":"F32","shape":[2],"data_offsets":[0,8])";
    return {
        {"empty file", {}, ErrorCode::kParseError, "shorter than the 8-byte header length"},
        {"truncated header length", Bytes(5, std::byte{1}), ErrorCode::kParseError,
         "shorter than the 8-byte header length"},
        {"zero header length", raw_file(0, ""), ErrorCode::kParseError, "header length is 0"},
        {"header over the cap", raw_file(kMaxHeaderBytes + 1, "{}"), ErrorCode::kOutOfRange,
         "exceeds the 100 MB cap"},
        {"huge header length", raw_file(~uint64_t{0}, "{}"), ErrorCode::kOutOfRange,
         "exceeds the 100 MB cap"},
        {"header past end of file", raw_file(1000, "{}"), ErrorCode::kOutOfRange,
         "header length 1000 is past the end of the file"},
        {"non-object JSON", st_file("[1,2]"), ErrorCode::kParseError,
         "header must be a JSON object starting with '{'"},
        {"bad JSON", st_file(R"({"t": )"), ErrorCode::kParseError, "invalid JSON"},
        {"trailing junk after JSON", st_file("{} x"), ErrorCode::kParseError, "invalid JSON"},
        {"NUL padding", st_file(std::string("{}\0\0", 4)), ErrorCode::kParseError, "invalid JSON"},
        {"invalid UTF-8 in a name",
         st_file("{\"\xff\":{\"dtype\":\"I8\",\"shape\":[1],\"data_offsets\":[0,1]}}", pattern(1)),
         ErrorCode::kParseError, "invalid JSON"},
        {"entry not an object", st_file(R"({"t":5})"), ErrorCode::kParseError,
         "tensor 't': entry must be a JSON object"},
        {"unsupported dtype",
         st_file(one_tensor(R"("dtype":"F64","shape":[1],"data_offsets":[0,8])"), pattern(8)),
         ErrorCode::kUnsupported, "tensor 't': dtype F64 is not supported"},
        {"unknown dtype",
         st_file(one_tensor(R"("dtype":"Q9","shape":[1],"data_offsets":[0,1])"), pattern(1)),
         ErrorCode::kParseError, "tensor 't': unknown dtype \"Q9\""},
        {"lower-case dtype",
         st_file(one_tensor(R"("dtype":"f32","shape":[1],"data_offsets":[0,4])"), pattern(4)),
         ErrorCode::kParseError, "unknown dtype \"f32\""},
        {"dtype not a string",
         st_file(one_tensor(R"("dtype":1,"shape":[1],"data_offsets":[0,4])"), pattern(4)),
         ErrorCode::kParseError, "tensor 't': dtype must be a string"},
        {"missing dtype", st_file(one_tensor(R"("shape":[2],"data_offsets":[0,8])"), pattern(8)),
         ErrorCode::kParseError, "tensor 't': missing dtype"},
        {"missing shape", st_file(one_tensor(R"("dtype":"F32","data_offsets":[0,8])"), pattern(8)),
         ErrorCode::kParseError, "tensor 't': missing shape"},
        {"missing data_offsets", st_file(one_tensor(R"("dtype":"F32","shape":[2])"), pattern(8)),
         ErrorCode::kParseError, "tensor 't': missing data_offsets"},
        {"unknown field", st_file(one_tensor(ok_body + R"(,"extra":1)"), pattern(8)),
         ErrorCode::kParseError, "tensor 't': unknown field \"extra\""},
        {"duplicate field",
         st_file(one_tensor(R"("dtype":"F32","dtype":"F32","shape":[2],"data_offsets":[0,8])"),
                 pattern(8)),
         ErrorCode::kParseError, "tensor 't': duplicate field \"dtype\""},
        {"negative dim",
         st_file(one_tensor(R"("dtype":"F32","shape":[-2],"data_offsets":[0,8])"), pattern(8)),
         ErrorCode::kParseError, "tensor 't': shape dims must be non-negative integers"},
        {"fractional dim",
         st_file(one_tensor(R"("dtype":"F32","shape":[2.0],"data_offsets":[0,8])"), pattern(8)),
         ErrorCode::kParseError, "tensor 't': shape dims must be non-negative integers"},
        {"dim above int64",
         st_file(one_tensor(R"("dtype":"I8","shape":[9223372036854775808],"data_offsets":[0,1])"),
                 pattern(1)),
         ErrorCode::kOutOfRange, "tensor 't': shape dim 9223372036854775808 is too large"},
        {"shape product overflows",
         st_file(one_tensor(R"("dtype":"I8","shape":[4294967296,4294967296],"data_offsets":[0,1])"),
                 pattern(1)),
         ErrorCode::kOutOfRange, "tensor 't': shape [4294967296, 4294967296] overflows"},
        {"byte size overflows",
         st_file(one_tensor(R"("dtype":"F32","shape":[4611686018427387904],"data_offsets":[0,1])"),
                 pattern(1)),
         ErrorCode::kOutOfRange,
         "tensor 't': byte size of shape [4611686018427387904] x F32 overflows"},
        {"rank above 8",
         st_file(one_tensor(R"("dtype":"I8","shape":[1,1,1,1,1,1,1,1,1],"data_offsets":[0,1])"),
                 pattern(1)),
         ErrorCode::kOutOfRange, "tensor 't': shape has more than 8 dims"},
        {"shape not an array",
         st_file(one_tensor(R"("dtype":"I8","shape":1,"data_offsets":[0,1])"), pattern(1)),
         ErrorCode::kParseError, "tensor 't': shape must be an array"},
        {"nested shape",
         st_file(one_tensor(R"("dtype":"I8","shape":[[1]],"data_offsets":[0,1])"), pattern(1)),
         ErrorCode::kParseError, "tensor 't': shape dims must be non-negative integers"},
        {"one offset",
         st_file(one_tensor(R"("dtype":"I8","shape":[1],"data_offsets":[0])"), pattern(1)),
         ErrorCode::kParseError, "tensor 't': data_offsets must be [begin, end]"},
        {"three offsets",
         st_file(one_tensor(R"("dtype":"I8","shape":[1],"data_offsets":[0,1,2])"), pattern(1)),
         ErrorCode::kParseError, "tensor 't': data_offsets must be [begin, end]"},
        {"negative offset",
         st_file(one_tensor(R"("dtype":"I8","shape":[1],"data_offsets":[-1,0])"), pattern(1)),
         ErrorCode::kParseError, "tensor 't': data_offsets must be [begin, end]"},
        {"begin after end",
         st_file(one_tensor(R"("dtype":"I8","shape":[0],"data_offsets":[1,0])"), pattern(1)),
         ErrorCode::kOutOfRange, "tensor 't': data_offsets begin 1 is after end 0"},
        {"shape and size mismatch",
         st_file(one_tensor(R"("dtype":"F32","shape":[3],"data_offsets":[0,8])"), pattern(8)),
         ErrorCode::kParseError,
         "tensor 't': shape [3] x F32 is 12 bytes but data_offsets cover 8"},
        {"offsets past end of file",
         st_file(one_tensor(R"("dtype":"F32","shape":[2],"data_offsets":[0,8])"), pattern(4)),
         ErrorCode::kOutOfRange, "tensor 't': data_offsets end 8 is past the 4-byte data section"},
        {"duplicate tensor name",
         st_file(
             R"({"t":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},"t":{"dtype":"I8","shape":[1],"data_offsets":[1,2]}})",
             pattern(2)),
         ErrorCode::kParseError, "duplicate tensor name 't'"},
        {"duplicate metadata", st_file(R"({"__metadata__":{},"__metadata__":{}})"),
         ErrorCode::kParseError, "duplicate __metadata__"},
        {"duplicate metadata key", st_file(R"({"__metadata__":{"a":"1","a":"2"}})"),
         ErrorCode::kParseError, "__metadata__: duplicate key \"a\""},
        {"metadata value not a string", st_file(R"({"__metadata__":{"a":1}})"),
         ErrorCode::kParseError, "__metadata__: value of \"a\" must be a string"},
        {"metadata not an object", st_file(R"({"__metadata__":"x"})"), ErrorCode::kParseError,
         "__metadata__ must be an object of strings"},
        {"overlapping offsets",
         st_file(
             R"({"a":{"dtype":"I8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"I8","shape":[4],"data_offsets":[2,6]}})",
             pattern(6)),
         ErrorCode::kParseError, "tensors 'a' and 'b' overlap"},
        {"hole between tensors",
         st_file(
             R"({"a":{"dtype":"I8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"I8","shape":[2],"data_offsets":[4,6]}})",
             pattern(6)),
         ErrorCode::kParseError, "2 bytes between tensors 'a' and 'b' are not covered"},
        {"hole at the start",
         st_file(one_tensor(R"("dtype":"I8","shape":[2],"data_offsets":[2,4])"), pattern(4)),
         ErrorCode::kParseError, "2 bytes before tensor 't' are not covered"},
        {"trailing data",
         st_file(one_tensor(R"("dtype":"I8","shape":[2],"data_offsets":[0,2])"), pattern(5)),
         ErrorCode::kParseError, "3 bytes after the last tensor are not covered"},
        {"data but no tensors", st_file("{}", pattern(3)), ErrorCode::kParseError,
         "3 bytes after the last tensor are not covered"},
    };
}

TEST(SafetensorsParser, MalformedCorpusIsRefusedWithClearErrors) {
    for (const BadCase& c : malformed_corpus()) {
        SCOPED_TRACE(c.label);
        const auto header = parse_safetensors(c.file);
        ASSERT_FALSE(header.ok());
        EXPECT_EQ(header.status().code(), c.code) << header.status().to_string();
        EXPECT_NE(header.status().message().find(c.message), std::string_view::npos)
            << "got: " << header.status().to_string() << "\nwant substring: " << c.message;
    }
}

// Every prefix of a valid file and every single-byte flip in its header must return a Status,
// never crash or read out of bounds (ASan checks the second part).
TEST(SafetensorsParser, TruncationsAndByteFlipsNeverCrash) {
    const Bytes file =
        valid_file({{"w", "F16", {2, 2}, 8}, {"b", "F32", {2}, 8}}, R"({"format":"pt"})");
    for (size_t n = 0; n < file.size(); ++n) {
        const auto header = parse_safetensors(std::span<const std::byte>(file.data(), n));
        EXPECT_FALSE(header.ok()) << "prefix of " << n << " bytes was accepted";
    }
    const size_t header_end = file.size() - 16;
    for (size_t i = 0; i < header_end; ++i) {
        for (const int x : {0x01, 0x20, 0x80, 0xFF}) {
            Bytes copy = file;
            copy[i] ^= static_cast<std::byte>(x);
            static_cast<void>(parse_safetensors(copy));
        }
    }
}

}  // namespace
