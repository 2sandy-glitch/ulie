// SPDX-License-Identifier: Apache-2.0
// gguf_reader_test.cpp: the strict GGUF reader (T41) on hand-built files: a valid file reads back
// exactly; every kind of malformed file is refused with the right error code, never a crash; every
// truncation of a valid file is refused. Every case runs against both header parsers, the C++ one
// and the safe-Rust one (RFC-0004), and the two must agree on tables, error codes and messages.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "gguf/gguf_parser.h"
#include "gguf_parser_compare.h"
#include "gguf_test_util.h"
#include "loader_test_util.h"
#include "ulie/gguf.h"
#include "ulie/status.h"
#include "ulie_gguf.h"

namespace {

using ulie::ErrorCode;
using ulie::loader::GgmlType;
using ulie::loader::GgufFile;
using ulie::loader::testing::GgufBuilder;
using Tensor = GgufBuilder::Tensor;

constexpr uint32_t kF32 = 0;
constexpr uint32_t kQ8_0 = 8;
constexpr uint32_t kQ4_K = 12;
constexpr uint32_t kI8 = 24;

// Two tensors and one of each common metadata kind.
GgufBuilder valid() {
    GgufBuilder b;
    b.kv_string("general.architecture", "qwen3");
    b.kv_u32("qwen3.block_count", 28);
    b.kv_i32("test.negative", -5);
    b.kv_f32("qwen3.rope.freq_base", 1000000.0F);
    b.kv_bool("test.flag", true);
    b.kv_strings("tokenizer.ggml.tokens", {"a", "b", "<|im_end|>"});
    b.kv_i32s("tokenizer.ggml.token_type", {1, 1, 3});
    b.tensor({.name = "w.f32", .ne = {3, 2}, .type = kF32, .nbytes = 24});
    b.tensor({.name = "w.q8", .ne = {64, 2}, .type = kQ8_0, .nbytes = 4 * 34});
    return b;
}

using ParseFn = ulie::Result<ulie::loader::detail::GgufHeader> (*)(std::span<const std::byte>);

// The parser under test; set by the fixture for each parameter.
ParseFn g_parse = &ulie::loader::detail::parse_gguf_cpp;

ulie::Result<ulie::loader::detail::GgufHeader> parse_gguf(std::span<const std::byte> file) {
    return g_parse(file);
}

struct ParserCase {
    const char* name;
    ParseFn parse;
};

class GgufReader : public ::testing::TestWithParam<ParserCase> {
protected:
    void SetUp() override { g_parse = GetParam().parse; }

    void TearDown() override { g_parse = &ulie::loader::detail::parse_gguf_cpp; }
};

ErrorCode code_of(const GgufBuilder& b) {
    const auto bytes = b.build();
    return parse_gguf(bytes).status().code();
}

TEST_P(GgufReader, ValidFileReadsBack) {
    const auto bytes = valid().build();
    auto h = parse_gguf(bytes);
    ASSERT_TRUE(h.ok()) << h.status().to_string();
    EXPECT_EQ(h->version, 3U);
    EXPECT_EQ(h->alignment, 32U);
    EXPECT_EQ(h->data_offset % 32, 0U);
    ASSERT_EQ(h->tensors.size(), 2U);
    EXPECT_EQ(h->tensors[0].name, "w.f32");
    EXPECT_EQ(h->tensors[0].shape, (std::vector<int64_t>{2, 3}));  // reversed to row-major
    EXPECT_EQ(h->tensors[0].offset, h->data_offset);
    EXPECT_EQ(h->tensors[0].nbytes, 24U);
    EXPECT_EQ(h->tensors[1].type, GgmlType::kQ8_0);
    EXPECT_EQ(h->tensors[1].shape, (std::vector<int64_t>{2, 64}));
    EXPECT_EQ(h->tensors[1].offset, h->data_offset + 32);  // 24 bytes padded to 32
    EXPECT_EQ(h->tensors[1].nbytes, 136U);
    ASSERT_EQ(h->metadata.size(), 7U);
    EXPECT_EQ(std::get<std::string>(h->metadata[0].value), "qwen3");
    EXPECT_EQ(std::get<std::vector<std::string>>(h->metadata[5].value).at(2), "<|im_end|>");
    EXPECT_EQ(std::get<std::vector<int64_t>>(h->metadata[6].value).at(2), 3);
}

// GGUF knows no rank: in ggml every tensor has four dims. llama.cpp writes all of them since its
// pull request 31845 (December 2026); older files leave out the outer dims of 1, or some of them.
// The shape is the same for all of these files.
TEST_P(GgufReader, OuterDimsOfOneAreDropped) {
    struct Case {
        std::vector<uint64_t> ne;  // innermost first, as stored
        std::vector<int64_t> shape;
    };

    const std::vector<Case> cases = {
        {.ne = {256, 3, 1, 1}, .shape = {3, 256}},  // a matrix from a current llama.cpp
        {.ne = {256, 3, 1}, .shape = {3, 256}},
        {.ne = {256, 1, 1, 1}, .shape = {256}},  // a vector
        {.ne = {256, 1}, .shape = {256}},        // also a matrix with one row
        {.ne = {256, 1, 3, 1}, .shape = {3, 1, 256}},
    };
    for (const Case& c : cases) {
        const uint64_t rows = c.ne[1] * (c.ne.size() > 2 ? c.ne[2] : 1);
        GgufBuilder b;
        b.tensor({.name = "w", .ne = c.ne, .type = kQ4_K, .nbytes = rows * 144});
        const auto h = parse_gguf(b.build());
        ASSERT_TRUE(h.ok()) << h.status().to_string();
        EXPECT_EQ(h->tensors[0].shape, c.shape);
        EXPECT_EQ(h->tensors[0].nbytes, rows * 144);
    }
}

// Every shape with dims of 1, 2, 3 and 5, in every form a file can write it.
TEST_P(GgufReader, AShapeStandsForTheFourDimsOfGgml) {
    constexpr std::array<uint64_t, 4> kDims{1, 2, 3, 5};
    for (size_t i = 0; i < 256; ++i) {
        const std::array<uint64_t, 4> ne{kDims[i % 4], kDims[i / 4 % 4], kDims[i / 16 % 4],
                                         kDims[i / 64]};
        const uint64_t nbytes = 4 * ne[0] * ne[1] * ne[2] * ne[3];
        for (size_t dims = 4; dims == 4 || (dims >= 1 && ne[dims] == 1); --dims) {
            GgufBuilder b;
            b.tensor({.name = "w",
                      .ne = {ne.begin(), ne.begin() + static_cast<std::ptrdiff_t>(dims)},
                      .type = kF32,
                      .nbytes = nbytes});
            const auto h = parse_gguf(b.build());
            ASSERT_TRUE(h.ok()) << h.status().to_string();
            const std::vector<int64_t>& shape = h->tensors[0].shape;
            ASSERT_TRUE(!shape.empty() && shape.size() <= 4);
            EXPECT_TRUE(shape.size() == 1 || shape[0] != 1) << "an outer dim of 1 is left";
            std::array<uint64_t, 4> back{1, 1, 1, 1};
            std::ranges::copy(shape.rbegin(), shape.rend(), back.begin());
            EXPECT_EQ(back, ne) << "written with " << dims << " dims";
            EXPECT_EQ(h->tensors[0].nbytes, nbytes);
        }
    }
}

TEST_P(GgufReader, FileOpensWithTypedLookupsAndTensorBytes) {
    const ulie::loader::testing::TempDir dir;
    const auto bytes = valid().build();
    ulie::loader::testing::write_file(dir / "m.gguf", bytes);
    auto f = GgufFile::open(dir / "m.gguf");
    ASSERT_TRUE(f.ok()) << f.status().to_string();
    const GgufFile& g = **f;
    EXPECT_EQ(*g.get_string("general.architecture"), "qwen3");
    EXPECT_EQ(*g.get_uint("qwen3.block_count"), 28U);
    EXPECT_EQ(*g.get_int("qwen3.block_count"), 28);
    EXPECT_EQ(*g.get_int("test.negative"), -5);
    EXPECT_DOUBLE_EQ(*g.get_float("qwen3.rope.freq_base"), 1e6);
    EXPECT_TRUE(*g.get_bool("test.flag"));
    EXPECT_EQ(g.get_uint("test.negative").status().code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(g.get_string("qwen3.block_count").status().code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(g.get_uint("no.such.key").status().code(), ErrorCode::kNotFound);
    const auto* q8 = g.find("w.q8");
    ASSERT_NE(q8, nullptr);
    const auto data = g.bytes(*q8);
    ASSERT_EQ(data.size(), 136U);
    EXPECT_EQ(data[0], std::byte{32});  // the builder's pattern: byte i of the data is i & 0xFF
    EXPECT_EQ(g.find("missing"), nullptr);
    const ulie::loader::GgufTensorInfo stranger = *q8;
    EXPECT_TRUE(g.bytes(stranger).empty());  // not one of this file's own records
}

TEST_P(GgufReader, CustomAlignmentIsHonoured) {
    GgufBuilder b = valid();
    b.alignment = 64;
    b.kv_u32("general.alignment", 64);
    const auto bytes = b.build();
    auto h = parse_gguf(bytes);
    ASSERT_TRUE(h.ok()) << h.status().to_string();
    EXPECT_EQ(h->alignment, 64U);
    EXPECT_EQ(h->tensors[1].offset - h->data_offset, 64U);
}

TEST_P(GgufReader, EveryTruncationIsRefused) {
    // Any cut before the end of the last tensor's data is refused. (The padding after the last
    // tensor is optional, so a cut inside it is a valid file.)
    const auto bytes = valid().build();
    const auto full = parse_gguf(bytes);
    ASSERT_TRUE(full.ok());
    const size_t data_end = full->tensors.back().offset + full->tensors.back().nbytes;
    EXPECT_TRUE(parse_gguf(std::span(bytes).first(data_end)).ok());
    for (size_t n = 0; n < data_end; ++n) {
        const auto r = parse_gguf(std::span(bytes).first(n));
        ASSERT_FALSE(r.ok()) << "prefix of " << n << " bytes was accepted";
    }
}

TEST_P(GgufReader, RefusesBadMagicAndVersions) {
    GgufBuilder b = valid();
    b.magic = 0x4C4D4747U;  // "GGML"
    EXPECT_EQ(code_of(b), ErrorCode::kParseError);
    for (const uint32_t v : {0U, 1U, 4U, 0x03000000U}) {
        b = valid();
        b.version = v;
        EXPECT_EQ(code_of(b), ErrorCode::kUnsupported) << "version " << v;
    }
    b = valid();
    b.version = 2;
    EXPECT_TRUE(parse_gguf(b.build()).ok());
}

TEST_P(GgufReader, RefusesOverflowingAndLyingCounts) {
    GgufBuilder b = valid();
    b.tensor_count = uint64_t{1} << 40U;
    EXPECT_EQ(code_of(b), ErrorCode::kOutOfRange);
    b = valid();
    b.kv_count = ~uint64_t{0};
    EXPECT_EQ(code_of(b), ErrorCode::kOutOfRange);
    b = valid();
    b.kv_count = 9;  // two more than present: runs into the tensor index and fails
    EXPECT_FALSE(parse_gguf(b.build()).ok());
    b = valid();
    b.tensor_count = 3;
    EXPECT_EQ(code_of(b), ErrorCode::kParseError);
}

TEST_P(GgufReader, RefusesBadMetadata) {
    const auto with = [](auto add) {
        GgufBuilder b = valid();
        add(b);
        return code_of(b);
    };
    // A string length far past the cap, and one past the end of the file.
    EXPECT_EQ(with([](GgufBuilder& b) { b.kv("k", 8, GgufBuilder::enc(~uint64_t{0})); }),
              ErrorCode::kOutOfRange);
    EXPECT_EQ(with([](GgufBuilder& b) { b.kv("k", 8, GgufBuilder::enc(uint64_t{1000})); }),
              ErrorCode::kParseError);
    // Array: over the item cap, more items than bytes, nested, unknown item type.
    auto array = [](uint32_t type, uint64_t count) {
        auto v = GgufBuilder::enc(type);
        const auto c = GgufBuilder::enc(count);
        v.insert(v.end(), c.begin(), c.end());
        return v;
    };
    EXPECT_EQ(with([&](GgufBuilder& b) { b.kv("k", 9, array(4, uint64_t{1} << 30U)); }),
              ErrorCode::kOutOfRange);
    EXPECT_EQ(with([&](GgufBuilder& b) { b.kv("k", 9, array(4, 1000000)); }),
              ErrorCode::kParseError);
    EXPECT_EQ(with([&](GgufBuilder& b) { b.kv("k", 9, array(9, 1)); }), ErrorCode::kUnsupported);
    EXPECT_EQ(with([&](GgufBuilder& b) { b.kv("k", 9, array(13, 1)); }), ErrorCode::kUnsupported);
    // Unknown value type, a bool that is not 0 or 1, a duplicate key, bad keys.
    EXPECT_EQ(with([](GgufBuilder& b) { b.kv("k", 13, GgufBuilder::enc(uint32_t{0})); }),
              ErrorCode::kUnsupported);
    EXPECT_EQ(with([](GgufBuilder& b) { b.kv("k", 7, GgufBuilder::enc(uint8_t{2})); }),
              ErrorCode::kParseError);
    EXPECT_EQ(with([](GgufBuilder& b) { b.kv_u32("qwen3.block_count", 1); }),
              ErrorCode::kParseError);
    EXPECT_EQ(with([](GgufBuilder& b) { b.kv_u32("", 1); }), ErrorCode::kParseError);
    EXPECT_EQ(with([](GgufBuilder& b) { b.kv_u32("bad\nkey", 1); }), ErrorCode::kParseError);
    EXPECT_EQ(with([](GgufBuilder& b) { b.kv_u32(std::string(70000, 'k'), 1); }),
              ErrorCode::kOutOfRange);
    // general.alignment: must be a u32 power of two.
    EXPECT_EQ(with([](GgufBuilder& b) { b.kv_u64("general.alignment", 32); }),
              ErrorCode::kParseError);
    EXPECT_EQ(with([](GgufBuilder& b) { b.kv_u32("general.alignment", 48); }),
              ErrorCode::kOutOfRange);
    EXPECT_EQ(with([](GgufBuilder& b) { b.kv_u32("general.alignment", 0); }),
              ErrorCode::kOutOfRange);
}

TEST_P(GgufReader, RefusesBadTensorIndex) {
    const auto with = [](Tensor t) {
        GgufBuilder b = valid();
        b.tensor(std::move(t));
        return code_of(b);
    };
    EXPECT_EQ(with({.name = "w.f32", .ne = {4}, .type = kF32, .nbytes = 16}),
              ErrorCode::kParseError);  // duplicate name
    EXPECT_EQ(with({.name = "", .ne = {4}, .type = kF32, .nbytes = 16}), ErrorCode::kParseError);
    EXPECT_EQ(with({.name = std::string(64, 'n'), .ne = {4}, .type = kF32, .nbytes = 16}),
              ErrorCode::kOutOfRange);
    EXPECT_EQ(with({.name = "r0", .ne = {}, .type = kF32}), ErrorCode::kOutOfRange);
    EXPECT_EQ(with({.name = "r5", .ne = {1, 1, 1, 1, 1}, .type = kF32, .nbytes = 4}),
              ErrorCode::kOutOfRange);
    EXPECT_EQ(with({.name = "d0", .ne = {4, 0}, .type = kF32}), ErrorCode::kOutOfRange);
    EXPECT_EQ(with({.name = "big", .ne = {uint64_t{1} << 40U, uint64_t{1} << 40U}, .type = kF32}),
              ErrorCode::kOutOfRange);
    EXPECT_EQ(with({.name = "q", .ne = {100}, .type = kQ4_K, .nbytes = 144}),
              ErrorCode::kOutOfRange);  // 100 is not a multiple of the 256-element block
    // An outer dim of 1 is left out of the shape, but only after all dims were checked.
    constexpr uint64_t kHuge = uint64_t{1} << 40U;
    for (const std::vector<uint64_t>& ne :
         std::vector<std::vector<uint64_t>>{{64, 0, 1, 1},
                                            {64, 1, 0, 1},
                                            {64, 1, 1, 0},
                                            {0, 1, 1, 1},
                                            {kHuge, kHuge, 1, 1},
                                            {~uint64_t{0}, 1, 1, 1},
                                            {4, 1, 1, 1, 1}}) {
        EXPECT_EQ(with({.name = "d4", .ne = ne, .type = kF32, .nbytes = 16}),
                  ErrorCode::kOutOfRange)
            << ne[0] << ", " << ne[1] << ", " << ne[2] << ", " << ne[3];
    }
    EXPECT_EQ(with({.name = "q4", .ne = {1, 256, 1, 1}, .type = kQ4_K, .nbytes = 144}),
              ErrorCode::kOutOfRange);  // the innermost dim is 1
    for (const uint32_t unknown : {4U, 5U, 16U, 29U, 99U}) {
        EXPECT_EQ(with({.name = "u", .ne = {32}, .type = unknown, .nbytes = 32}),
                  ErrorCode::kUnsupported)
            << "type " << unknown;
    }
}

TEST_P(GgufReader, RefusesBadOffsets) {
    const auto with = [](uint64_t offset, uint64_t trailing = 0) {
        GgufBuilder b = valid();
        b.trailing = trailing;
        b.tensor({.name = "last", .ne = {8}, .type = kF32, .offset = offset, .nbytes = 32});
        return code_of(b);
    };
    // The valid two take bytes [0, 24) and [32, 168); the next aligned start is 192.
    EXPECT_EQ(with(192), ErrorCode::kOk);
    EXPECT_EQ(with(200), ErrorCode::kOutOfRange);      // misaligned
    EXPECT_EQ(with(160), ErrorCode::kOutOfRange);      // overlaps w.q8
    EXPECT_EQ(with(224), ErrorCode::kOutOfRange);      // a gap of hidden bytes
    EXPECT_EQ(with(192, 32), ErrorCode::kOutOfRange);  // bytes after the last tensor
    // An offset far past the end of the file.
    GgufBuilder b = valid();
    b.tensor({.name = "far",
              .ne = {8},
              .type = kF32,
              .offset = uint64_t{1} << 40U,
              .nbytes = 32,
              .sized = false});
    EXPECT_EQ(code_of(b), ErrorCode::kOutOfRange);
}

// Bytes of a metadata entry with a 2-byte key and a 16 MiB string.
constexpr uint64_t kStringCap = ulie::loader::detail::kGgufMaxStringBytes;
constexpr uint64_t kLongEntry = 8 + 2 + 4 + 8 + kStringCap;

// A file without tensors whose header is exactly `header_bytes` long: long entries, the last one
// shorter. The strings are NUL bytes.
std::vector<std::byte> file_with_header_of(uint64_t header_bytes) {
    std::vector<std::byte> file((header_bytes + 31) / 32 * 32);
    size_t pos = 0;
    const auto put = [&](auto v) {
        std::memcpy(file.data() + pos, &v, sizeof(v));
        pos += sizeof(v);
    };
    const uint64_t n_kv = (header_bytes - 24 + kLongEntry - 1) / kLongEntry;
    put(uint32_t{0x46554747U});
    put(uint32_t{3});
    put(uint64_t{0});
    put(n_kv);
    for (uint64_t i = 0; i < n_kv; ++i) {
        put(uint64_t{2});
        put('s');
        put(static_cast<char>('0' + i));
        put(uint32_t{8});
        const uint64_t text = std::min(kStringCap, header_bytes - pos - 8);
        put(text);
        pos += text;
    }
    return file;
}

TEST_P(GgufReader, HeaderMayFillTheCapExactly) {
    constexpr uint64_t kCap = ulie::loader::detail::kGgufMaxHeaderBytes;
    const auto fits = parse_gguf(file_with_header_of(kCap));
    ASSERT_TRUE(fits.ok()) << fits.status().to_string();
    EXPECT_EQ(fits->data_offset, kCap);
    EXPECT_EQ(parse_gguf(file_with_header_of(kCap + 1)).status().code(), ErrorCode::kOutOfRange);
}

TEST_P(GgufReader, StopsReadingAtTheHeaderCap) {
    // The parsed header takes several times the memory of its bytes in the file, so a header over
    // the cap must be refused at the cap, not after all of it is read. Here the seventh entry
    // crosses the cap; the bad key of the eighth is never seen.
    std::vector<std::byte> file = file_with_header_of(24 + 8 * kLongEntry);
    file[24 + 7 * kLongEntry + 8] = std::byte{1};
    const ulie::Status s = parse_gguf(file).status();
    EXPECT_EQ(s.code(), ErrorCode::kOutOfRange) << s.to_string();
}

// `n` different names with one std::hash value in libstdc++: its hash (MurmurHash64A, fixed seed)
// can be undone step by step, so the second half of a name cancels the first. In other standard
// libraries they are only names.
std::vector<std::string> names_with_one_hash(size_t n) {
    constexpr uint64_t kMul = 0xC6A4A7935BD1E995U;
    constexpr uint64_t kInverse = 0x5F7A0EA7E59B19BDU;
    static_assert(kMul * kInverse == 1);
    const auto mix = [](uint64_t k, uint64_t m) {
        k *= m;
        k ^= k >> 47U;
        return k * m;
    };
    std::vector<std::string> names;
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t state = (0xC70F6907U ^ (16 * kMul) ^ mix(i, kMul)) * kMul;
        const std::array<uint64_t, 2> halves{i, mix(state, kInverse)};
        std::string name(16, '\0');
        std::memcpy(name.data(), halves.data(), 16);
        names.push_back(std::move(name));
    }
    return names;
}

// A valid file with one 1-byte tensor for each name.
std::vector<std::byte> file_with_names(const std::vector<std::string>& names) {
    GgufBuilder b;
    b.alignment = 1;
    b.kv_u32("general.alignment", 1);
    for (const std::string& name : names) {
        b.tensor({.name = name, .ne = {1}, .type = kI8, .nbytes = 1});
    }
    return b.build();
}

// Tensor names come from the file, so nobody may choose them to make the reader slow: in a hash
// table, names with one hash value turn every lookup into a walk over all of them. The time limit
// is far above what a sorted container needs and far below that walk.
constexpr size_t kManyNames = 60000;
constexpr std::chrono::seconds kNamesLimit{5};

TEST_P(GgufReader, NamesWithOneHashDoNotSlowTheParser) {
    const auto bytes = file_with_names(names_with_one_hash(kManyNames));
    const auto start = std::chrono::steady_clock::now();
    const auto h = parse_gguf(bytes);
    EXPECT_LT(std::chrono::steady_clock::now() - start, kNamesLimit);
    ASSERT_TRUE(h.ok()) << h.status().to_string();
    EXPECT_EQ(h->tensors.size(), kManyNames);
}

TEST_P(GgufReader, KnowsTheBlockLayouts) {
    EXPECT_EQ(ulie::loader::ggml_block(12).elements, 256U);
    EXPECT_EQ(ulie::loader::ggml_block(12).bytes, 144U);
    EXPECT_EQ(ulie::loader::ggml_block(14).bytes, 210U);
    EXPECT_EQ(ulie::loader::ggml_block(30).bytes, 2U);
    EXPECT_EQ(ulie::loader::ggml_block(4).elements, 0U);  // removed from ggml
    EXPECT_EQ(ulie::loader::ggml_type_name(13), "Q5_K");
    EXPECT_EQ(ulie::loader::ggml_type_name(99), "unknown");
}

TEST(GgufFileOpen, NamesWithOneHashDoNotSlowTheLookups) {
    const ulie::loader::testing::TempDir dir;
    const auto names = names_with_one_hash(kManyNames);
    ulie::loader::testing::write_file(dir / "names.gguf", file_with_names(names));
    const auto start = std::chrono::steady_clock::now();
    auto f = GgufFile::open(dir / "names.gguf");
    ASSERT_TRUE(f.ok()) << f.status().to_string();
    for (size_t i = 0; i < names.size(); ++i) {
        ASSERT_EQ((*f)->find(names[i]), &(*f)->tensors()[i]);
    }
    EXPECT_LT(std::chrono::steady_clock::now() - start, kNamesLimit);
}

TEST_P(GgufReader, OpenNamesTheFile) {
    const ulie::loader::testing::TempDir dir;
    auto bytes = valid().build();
    bytes[0] = std::byte{'X'};
    ulie::loader::testing::write_file(dir / "bad.gguf", bytes);
    auto f = GgufFile::open(dir / "bad.gguf");
    ASSERT_FALSE(f.ok());
    EXPECT_NE(f.status().message().find("bad.gguf"), std::string::npos);
    EXPECT_EQ(GgufFile::open(dir / "none.gguf").status().code(), ErrorCode::kNotFound);
}

INSTANTIATE_TEST_SUITE_P(
    Parsers, GgufReader,
    ::testing::Values(ParserCase{"cpp", &ulie::loader::detail::parse_gguf_cpp},
                      ParserCase{"rust", &ulie::loader::detail::parse_gguf_rust}),
    [](const ::testing::TestParamInfo<ParserCase>& p) { return std::string(p.param.name); });

// Both parsers on the same input: the same error code and message, or the same header.
void expect_same(std::span<const std::byte> file, const std::string& what) {
    EXPECT_EQ(ulie::loader::testing::parser_difference(ulie::loader::detail::parse_gguf_cpp(file),
                                                       ulie::loader::detail::parse_gguf_rust(file)),
              "")
        << what;
}

TEST(GgufParserAgreement, SameTablesErrorsAndMessages) {
    std::vector<std::pair<std::string, GgufBuilder>> cases;
    cases.emplace_back("valid", valid());
    GgufBuilder b = valid();
    b.alignment = 64;
    b.kv_u32("general.alignment", 64);
    cases.emplace_back("alignment 64", b);
    b = valid();
    b.magic = 0x4C4D4747U;
    cases.emplace_back("bad magic", b);
    for (const uint32_t v : {0U, 1U, 4U}) {
        b = valid();
        b.version = v;
        cases.emplace_back("version " + std::to_string(v), b);
    }
    b = valid();
    b.tensor_count = uint64_t{1} << 40U;
    cases.emplace_back("tensor count", b);
    b = valid();
    b.kv_count = ~uint64_t{0};
    cases.emplace_back("kv count", b);
    b = valid();
    b.kv_u32("qwen3.block_count", 1);
    cases.emplace_back("duplicate key", b);
    b = valid();
    b.kv_u32("general.alignment", 48);
    cases.emplace_back("alignment 48", b);
    b = valid();
    b.min_dims = 4;
    cases.emplace_back("four dims", b);
    b.tensor({.name = "zero", .ne = {64, 0}, .type = kF32});
    cases.emplace_back("four dims, one of them 0", b);
    b = valid();
    b.tensor({.name = "r5", .ne = {1, 1, 1, 1, 1}, .type = kF32, .nbytes = 4});
    cases.emplace_back("rank 5", b);
    b = valid();
    b.tensor({.name = "u", .ne = {32}, .type = 99, .nbytes = 32});
    cases.emplace_back("unknown type", b);
    b = valid();
    b.tensor({.name = "q", .ne = {100}, .type = kQ4_K, .nbytes = 144});
    cases.emplace_back("block multiple", b);
    for (const uint64_t off : {200U, 160U, 224U}) {
        b = valid();
        b.tensor({.name = "last", .ne = {8}, .type = kF32, .offset = off, .nbytes = 32});
        cases.emplace_back("offset " + std::to_string(off), b);
    }
    b = valid();
    b.kv_f32("test.nan", std::numeric_limits<float>::quiet_NaN());
    cases.emplace_back("a NaN value", b);
    b = {};
    for (int i = 0; i < 40; ++i) {  // enough for std::sort to reorder equal keys
        b.tensor({.name = "t" + std::to_string(i),
                  .ne = {1},
                  .type = kF32,
                  .offset = i % 2 == 0 ? 0U : 32U,
                  .nbytes = 4});
    }
    cases.emplace_back("many tensors at two offsets", b);
    for (const auto& [what, builder] : cases) {
        expect_same(builder.build(), what);
    }
    const auto bytes = valid().build();
    for (size_t n = 0; n < bytes.size(); n += 7) {
        expect_same(std::span(bytes).first(n), "prefix " + std::to_string(n));
    }
}

// A comparison that misses a field would make every agreement check, and the differential fuzz
// target, pass without checking it.
TEST(GgufParserAgreement, TheComparisonSeesEveryField) {
    using Header = ulie::loader::detail::GgufHeader;
    using ulie::Status;
    const auto difference = ulie::loader::testing::parser_difference;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Header h;
    h.metadata = {{"number", 0.0}, {"list", std::vector<double>{1.0, nan}}, {"nan", nan}};
    h.tensors = {{.name = "w", .shape = {2, 3}, .offset = 64, .nbytes = 24}};
    EXPECT_EQ(difference(h, h), "");

    const std::vector<std::pair<std::string, void (*)(Header&)>> changes = {
        {"version", [](Header& x) { ++x.version; }},
        {"alignment", [](Header& x) { x.alignment *= 2; }},
        {"data offset", [](Header& x) { ++x.data_offset; }},
        {"one key less", [](Header& x) { x.metadata.pop_back(); }},
        {"key", [](Header& x) { x.metadata[0].key = "other"; }},
        {"type of a value", [](Header& x) { x.metadata[0].value = uint64_t{0}; }},
        {"sign of zero", [](Header& x) { x.metadata[0].value = -0.0; }},
        {"list item", [](Header& x) { x.metadata[1].value = std::vector<double>{1.0, 2.0}; }},
        {"list length", [](Header& x) { x.metadata[1].value = std::vector<double>{1.0}; }},
        {"one tensor less", [](Header& x) { x.tensors.pop_back(); }},
        {"name", [](Header& x) { x.tensors[0].name = "v"; }},
        {"type", [](Header& x) { x.tensors[0].type = ulie::loader::GgmlType::kI32; }},
        {"shape", [](Header& x) { x.tensors[0].shape = {3, 2}; }},
        {"offset", [](Header& x) { x.tensors[0].offset = 32; }},
        {"nbytes", [](Header& x) { x.tensors[0].nbytes = 12; }},
    };
    for (const auto& [what, change] : changes) {
        Header changed = h;
        change(changed);
        EXPECT_NE(difference(h, changed), "") << what;
    }

    const Status error = Status::parse_error("text");
    EXPECT_EQ(difference(error, error), "");
    EXPECT_NE(difference(error, h), "");
    EXPECT_NE(difference(h, error), "");
    EXPECT_NE(difference(error, Status::out_of_range("text")), "");
    EXPECT_NE(difference(error, Status::parse_error("other")), "");
}

TEST(GgufParserAgreement, RustCapsMatchCpp) {
    namespace d = ulie::loader::detail;
    UlieGgufCaps caps{};
    ASSERT_EQ(ulie_gguf_caps(&caps), ULIE_TOK_OK);
    EXPECT_EQ(caps.max_header_bytes, d::kGgufMaxHeaderBytes);
    EXPECT_EQ(caps.max_tensors, d::kGgufMaxTensors);
    EXPECT_EQ(caps.max_keys, d::kGgufMaxKeys);
    EXPECT_EQ(caps.max_key_bytes, d::kGgufMaxKeyBytes);
    EXPECT_EQ(caps.max_string_bytes, d::kGgufMaxStringBytes);
    EXPECT_EQ(caps.max_array_items, d::kGgufMaxArrayItems);
    EXPECT_EQ(caps.max_name_bytes, d::kGgufMaxNameBytes);
    EXPECT_EQ(caps.max_dims, d::kGgufMaxDims);
    EXPECT_EQ(caps.default_alignment, d::kGgufDefaultAlignment);
}

}  // namespace
