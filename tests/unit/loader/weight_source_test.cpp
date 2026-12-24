// SPDX-License-Identifier: Apache-2.0
// weight_source_test.cpp: WeightSource over single files, directories, shards, and pickle refusal.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "loader_test_util.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/status.h"
#include "ulie/tensor_view.h"

namespace {

using ulie::DType;
using ulie::ErrorCode;
using ulie::loader::MapMode;
using ulie::loader::OpenOptions;
using ulie::loader::WeightSource;
using ulie::loader::testing::Bytes;
using ulie::loader::testing::st_file;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::to_bytes;
using ulie::loader::testing::valid_file;
using ulie::loader::testing::write_file;
using ulie::loader::testing::write_text;

void expect_error(const ulie::Status& status, ErrorCode code, std::string_view text) {
    EXPECT_EQ(status.code(), code) << status.to_string();
    EXPECT_NE(status.message().find(text), std::string_view::npos)
        << "got: " << status.to_string() << "\nwant substring: " << text;
}

class WeightSourceModes : public ::testing::TestWithParam<MapMode> {};

TEST_P(WeightSourceModes, SingleFileViewsPointIntoTheFile) {
    const TempDir dir;
    const auto path = dir / "model.safetensors";
    const Bytes file = valid_file({{"w", "F16", {2, 3}, 12}, {"b", "I32", {3}, 12}}, "", 7);
    write_file(path, file);

    const auto src = WeightSource::open_safetensors(path, OpenOptions{GetParam()});
    ASSERT_TRUE(src.ok()) << src.status().to_string();
    const WeightSource& ws = **src;
    ASSERT_EQ(ws.tensors().size(), 2U);
    ASSERT_EQ(ws.files().size(), 1U);
    EXPECT_EQ(ws.files()[0], path);

    const auto* w = ws.find("w");
    ASSERT_NE(w, nullptr);
    EXPECT_EQ(ws.find("missing"), nullptr);
    const auto bytes = ws.bytes(*w);
    ASSERT_EQ(bytes.size(), 12U);
    for (size_t i = 0; i < bytes.size(); ++i) {
        EXPECT_EQ(bytes[i], file[w->offset + i]);
    }

    const auto view = ws.view("w");
    ASSERT_TRUE(view.ok()) << view.status().to_string();
    EXPECT_EQ(view->device(), ulie::kHostDevice);
    EXPECT_EQ(view->dtype(), DType::kF16);
    EXPECT_EQ(view->numel(), 6);
    EXPECT_TRUE(view->is_contiguous());
    EXPECT_EQ(view->data(), static_cast<const void*>(bytes.data()));  // no copy
    expect_error(ws.view("nope").status(), ErrorCode::kNotFound, "no tensor named 'nope'");
}

// release() is a hint: the bytes stay readable and unchanged, mapped or read into memory, and a
// tensor of another source is ignored (ST9).
TEST_P(WeightSourceModes, ReleasedTensorsStayReadable) {
    const TempDir dir;
    const auto path = dir / "model.safetensors";
    // Several pages of data, so whole pages can go.
    const Bytes file = valid_file({{"a", "F16", {8192}, 16384}, {"b", "F16", {8192}, 16384}});
    write_file(path, file);
    const auto src = WeightSource::open_safetensors(path, OpenOptions{GetParam()});
    ASSERT_TRUE(src.ok()) << src.status().to_string();
    for (int round = 0; round < 2; ++round) {
        for (const auto& info : (*src)->tensors()) {
            const auto bytes = (*src)->bytes(info);
            ASSERT_EQ(bytes.size(), info.nbytes);
            for (size_t i = 0; i < bytes.size(); ++i) {
                ASSERT_EQ(bytes[i], file[info.offset + i]) << info.name << " byte " << i;
            }
            (*src)->release(info);
        }
    }
    ulie::loader::TensorInfo foreign = (*src)->tensors()[0];
    foreign.file_index = 5;
    (*src)->release(foreign);
    foreign.file_index = 0;
    foreign.offset = 1U << 30U;
    (*src)->release(foreign);
}

INSTANTIATE_TEST_SUITE_P(MapAndRead, WeightSourceModes,
                         ::testing::Values(MapMode::kMapOrRead, MapMode::kRead));

TEST(WeightSource, DirectoryWithModelSafetensors) {
    const TempDir dir;
    write_file(dir / "model.safetensors", valid_file({{"x", "BF16", {4}, 8}}));
    write_text(dir / "config.json", "{}");
    const auto src = WeightSource::open_safetensors(dir.path());
    ASSERT_TRUE(src.ok()) << src.status().to_string();
    EXPECT_EQ((*src)->tensors().size(), 1U);
}

TEST(WeightSource, BytesOfAForeignTensorIsEmpty) {
    const TempDir dir;
    write_file(dir / "model.safetensors", valid_file({{"x", "I8", {4}, 4}}));
    const auto src = WeightSource::open_safetensors(dir / "model.safetensors");
    ASSERT_TRUE(src.ok()) << src.status().to_string();
    ulie::loader::TensorInfo foreign = (*src)->tensors()[0];
    foreign.file_index = 5;
    EXPECT_TRUE((*src)->bytes(foreign).empty());
    foreign.file_index = 0;
    foreign.offset = 1U << 30U;
    EXPECT_TRUE((*src)->bytes(foreign).empty());
}

TEST(WeightSource, MissingPathIsNotFound) {
    const TempDir dir;
    expect_error(WeightSource::open_safetensors(dir / "nope.safetensors").status(),
                 ErrorCode::kNotFound, "nope.safetensors");
}

TEST(WeightSource, EmptyDirectoryIsNotFound) {
    const TempDir dir;
    expect_error(WeightSource::open_safetensors(dir.path()).status(), ErrorCode::kNotFound,
                 "no model.safetensors");
}

TEST(WeightSource, ErrorNamesTheFile) {
    const TempDir dir;
    write_file(dir / "model.safetensors", st_file(R"({"t":5})"));
    const auto src = WeightSource::open_safetensors(dir.path());
    expect_error(src.status(), ErrorCode::kParseError, "model.safetensors: tensor 't'");
}

// ---- Pickle refusal --------------------------------------------------------------------------

TEST(WeightSource, PickleExtensionsAreRefused) {
    const TempDir dir;
    for (const char* name : {"pytorch_model.bin", "model.pt", "model.pth", "model.ckpt", "x.pkl"}) {
        SCOPED_TRACE(name);
        write_text(dir / name, "not even read");
        expect_error(WeightSource::open_safetensors(dir / name).status(), ErrorCode::kUnsupported,
                     "pickle");
        expect_error(WeightSource::open_safetensors(dir / name).status(), ErrorCode::kUnsupported,
                     "convert it to safetensors");
    }
}

TEST(WeightSource, PickleMagicIsRefusedWhateverTheName) {
    const TempDir dir;
    for (uint8_t proto = 2; proto <= 5; ++proto) {
        SCOPED_TRACE(static_cast<int>(proto));
        // A protocol-N pickle: 0x80 N, then opcodes; never '{' at byte 8.
        Bytes pickle = {std::byte{0x80}, static_cast<std::byte>(proto)};
        const Bytes rest = to_bytes("}q\x00(X\x01\x00\x00\x00aq\x01K\x01u.");
        pickle.insert(pickle.end(), rest.begin(), rest.end());
        write_file(dir / "model.safetensors", pickle);
        expect_error(WeightSource::open_safetensors(dir.path()).status(), ErrorCode::kUnsupported,
                     "pickle");
    }
    // PyTorch's zip format (torch.save since 1.6) wraps a pickle.
    write_file(dir / "model.safetensors", to_bytes("PK\x03\x04\x14\x00\x00\x00\x08\x00rest"));
    expect_error(WeightSource::open_safetensors(dir.path()).status(), ErrorCode::kUnsupported,
                 "pickle");
}

TEST(WeightSource, DirectoryWithOnlyPickleIsRefused) {
    const TempDir dir;
    write_text(dir / "pytorch_model.bin", "x");
    write_text(dir / "config.json", "{}");
    expect_error(WeightSource::open_safetensors(dir.path()).status(), ErrorCode::kUnsupported,
                 "pytorch_model.bin is a pickle checkpoint");
}

// A valid safetensors file whose length field happens to start with 0x80 0x02 (header of exactly
// 640 bytes) is not mistaken for a pickle.
TEST(WeightSource, SafetensorsThatLooksLikePickleMagicStillLoads) {
    const TempDir dir;
    std::string header = R"({"x":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}})";
    header.resize(640, ' ');
    write_file(dir / "model.safetensors", st_file(header, {std::byte{9}}));
    const auto src = WeightSource::open_safetensors(dir.path());
    ASSERT_TRUE(src.ok()) << src.status().to_string();
    EXPECT_EQ((*src)->tensors().size(), 1U);
}

// ---- Sharded checkpoints ---------------------------------------------------------------------

constexpr const char* kIndex = "model.safetensors.index.json";

void write_two_shards(const TempDir& dir) {
    write_file(dir / "model-00001-of-00002.safetensors",
               valid_file({{"a", "F32", {2}, 8}, {"b", "F32", {1}, 4}}, "", 1));
    write_file(dir / "model-00002-of-00002.safetensors",
               valid_file({{"c", "BF16", {3}, 6}}, "", 2));
}

std::string index_json(std::string_view weight_map) {
    return R"({"metadata":{"total_size":18},"weight_map":)" + std::string(weight_map) + "}";
}

constexpr const char* kGoodMap =
    R"({"a":"model-00001-of-00002.safetensors","b":"model-00001-of-00002.safetensors",)"
    R"("c":"model-00002-of-00002.safetensors"})";

TEST(WeightSourceSharded, LoadsAllShards) {
    const TempDir dir;
    write_two_shards(dir);
    write_text(dir / kIndex, index_json(kGoodMap));
    for (const auto& path : {dir.path(), dir / kIndex}) {
        const auto src = WeightSource::open_safetensors(path);
        ASSERT_TRUE(src.ok()) << src.status().to_string();
        const WeightSource& ws = **src;
        ASSERT_EQ(ws.tensors().size(), 3U);
        ASSERT_EQ(ws.files().size(), 2U);
        const auto* c = ws.find("c");
        ASSERT_NE(c, nullptr);
        EXPECT_EQ(ws.files()[c->file_index].filename(), "model-00002-of-00002.safetensors");
        EXPECT_EQ(ws.bytes(*c).size(), 6U);
        EXPECT_EQ(ws.bytes(*c)[0], std::byte{2});  // pattern seed of shard 2
        EXPECT_EQ(ws.bytes(*ws.find("a"))[0], std::byte{1});
        EXPECT_TRUE(ws.view("b").ok());
    }
}

TEST(WeightSourceSharded, MissingShard) {
    const TempDir dir;
    write_two_shards(dir);
    std::filesystem::remove(dir / "model-00002-of-00002.safetensors");
    write_text(dir / kIndex, index_json(kGoodMap));
    expect_error(WeightSource::open_safetensors(dir.path()).status(), ErrorCode::kNotFound,
                 "shard model-00002-of-00002.safetensors listed in");
}

TEST(WeightSourceSharded, NameInTwoShards) {
    const TempDir dir;
    write_two_shards(dir);
    write_file(dir / "model-00002-of-00002.safetensors",
               valid_file({{"a", "F32", {2}, 8}, {"c", "BF16", {3}, 6}}));
    write_text(dir / kIndex, index_json(kGoodMap));
    expect_error(WeightSource::open_safetensors(dir.path()).status(), ErrorCode::kParseError,
                 "tensor 'a' is in both model-00001-of-00002.safetensors and "
                 "model-00002-of-00002.safetensors");
}

TEST(WeightSourceSharded, IndexNamesTensorAbsentFromItsShard) {
    const TempDir dir;
    write_two_shards(dir);
    write_text(
        dir / kIndex,
        index_json(
            R"({"a":"model-00001-of-00002.safetensors","b":"model-00001-of-00002.safetensors",)"
            R"("c":"model-00002-of-00002.safetensors","d":"model-00002-of-00002.safetensors"})"));
    expect_error(WeightSource::open_safetensors(dir.path()).status(), ErrorCode::kParseError,
                 "index lists tensor 'd' in model-00002-of-00002.safetensors, but that shard "
                 "does not have it");
}

TEST(WeightSourceSharded, IndexPointsAtTheWrongShard) {
    const TempDir dir;
    write_two_shards(dir);
    write_text(
        dir / kIndex,
        index_json(
            R"({"a":"model-00002-of-00002.safetensors","b":"model-00001-of-00002.safetensors",)"
            R"("c":"model-00002-of-00002.safetensors"})"));
    expect_error(WeightSource::open_safetensors(dir.path()).status(), ErrorCode::kParseError,
                 "index lists tensor 'a' in model-00002-of-00002.safetensors, but that shard "
                 "does not have it");
}

TEST(WeightSourceSharded, ShardTensorMissingFromIndex) {
    const TempDir dir;
    write_two_shards(dir);
    write_text(
        dir / kIndex,
        index_json(
            R"({"a":"model-00001-of-00002.safetensors","c":"model-00002-of-00002.safetensors"})"));
    expect_error(WeightSource::open_safetensors(dir.path()).status(), ErrorCode::kParseError,
                 "tensor 'b' in model-00001-of-00002.safetensors is not in the index");
}

TEST(WeightSourceSharded, BadIndexFiles) {
    struct Case {
        const char* label;
        std::string text;
        const char* message;
    };

    const std::vector<Case> cases = {
        {"bad JSON", "{", "invalid JSON"},
        {"not an object", "[]", "must be a JSON object"},
        {"no weight_map", R"({"metadata":{}})", "missing weight_map"},
        {"weight_map not an object", R"({"weight_map":[]})", "weight_map must be an object"},
        {"file name not a string", index_json(R"({"a":1})"), "weight_map value for 'a' must be"},
        {"duplicate weight_map key",
         index_json(
             R"({"a":"model-00001-of-00002.safetensors","a":"model-00001-of-00002.safetensors"})"),
         "duplicate key \"a\""},
        {"path traversal", index_json(R"({"a":"../model-00001-of-00002.safetensors"})"),
         "must be a plain *.safetensors file name"},
        {"absolute path", index_json(R"({"a":"/etc/passwd.safetensors"})"),
         "must be a plain *.safetensors file name"},
        {"not safetensors", index_json(R"({"a":"pytorch_model.bin"})"),
         "must be a plain *.safetensors file name"},
        {"empty weight_map", index_json("{}"), "weight_map is empty"},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.label);
        const TempDir dir;
        write_two_shards(dir);
        write_text(dir / kIndex, c.text);
        const auto src = WeightSource::open_safetensors(dir.path());
        ASSERT_FALSE(src.ok());
        EXPECT_EQ(src.status().code(), ErrorCode::kParseError) << src.status().to_string();
        EXPECT_NE(src.status().message().find(c.message), std::string_view::npos)
            << "got: " << src.status().to_string() << "\nwant substring: " << c.message;
        EXPECT_NE(src.status().message().find(kIndex), std::string_view::npos);
    }
}

TEST(WeightSourceSharded, SeveralSafetensorsWithoutIndexIsAmbiguous) {
    const TempDir dir;
    write_two_shards(dir);
    expect_error(WeightSource::open_safetensors(dir.path()).status(), ErrorCode::kNotFound,
                 "2 .safetensors files but no model.safetensors.index.json");
}

TEST(WeightSourceSharded, LoneSafetensorsFileInDirectoryLoads) {
    const TempDir dir;
    write_file(dir / "weights.safetensors", valid_file({{"x", "I8", {2}, 2}}));
    const auto src = WeightSource::open_safetensors(dir.path());
    ASSERT_TRUE(src.ok()) << src.status().to_string();
}

}  // namespace
