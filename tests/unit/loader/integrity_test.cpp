// SPDX-License-Identifier: Apache-2.0
// integrity_test.cpp: SHA-256 against NIST vectors, verify_file, and the model manifest.

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "integrity/sha256.h"
#include "loader_test_util.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace {

using ulie::ErrorCode;
using ulie::loader::parse_model_manifest;
using ulie::loader::sha256_file;
using ulie::loader::verify_file;
using ulie::loader::verify_model_files;
using ulie::loader::detail::Sha256;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::to_bytes;
using ulie::loader::testing::write_text;

std::string sha_hex(std::string_view text) {
    Sha256 sha;
    sha.update(to_bytes(text));
    return Sha256::to_hex(sha.finish());
}

// FIPS 180-4 examples (NIST CSRC "SHA256.pdf", "SHA256_2.pdf") and the 1,000,000 'a' vector.
TEST(Sha256, NistVectors) {
    EXPECT_EQ(sha_hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(sha_hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT_EQ(sha_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    EXPECT_EQ(
        sha_hex("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopq"
                "klmnopqrlmnopqrsmnopqrstnopqrstu"),
        "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");
    EXPECT_EQ(sha_hex(std::string(1000000, 'a')),
              "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

// Feeding the same bytes in odd-sized pieces gives the same digest (block-boundary handling).
TEST(Sha256, StreamingMatchesOneShot) {
    std::string text;
    for (int i = 0; i < 1000; ++i) {
        text += static_cast<char>('a' + ((i * 7) % 26));
    }
    const std::string want = sha_hex(text);
    for (const size_t piece : {1U, 3U, 55U, 56U, 63U, 64U, 65U, 127U}) {
        Sha256 sha;
        for (size_t at = 0; at < text.size(); at += piece) {
            sha.update(to_bytes(std::string_view(text).substr(at, piece)));
        }
        EXPECT_EQ(Sha256::to_hex(sha.finish()), want) << "piece " << piece;
    }
}

TEST(VerifyFile, GoodAndBad) {
    const TempDir dir;
    write_text(dir / "f.txt", "abc");
    const std::string good = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    EXPECT_EQ(sha256_file(dir / "f.txt").value_or(std::string{}), good);
    EXPECT_TRUE(verify_file(dir / "f.txt", good).ok());
    std::string upper = good;
    for (char& c : upper) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    EXPECT_TRUE(verify_file(dir / "f.txt", upper).ok());

    write_text(dir / "f.txt", "abd");  // one changed byte
    const ulie::Status bad = verify_file(dir / "f.txt", good);
    EXPECT_EQ(bad.code(), ErrorCode::kInvalidArgument);
    EXPECT_NE(bad.message().find("SHA-256 mismatch"), std::string_view::npos) << bad.to_string();
    EXPECT_NE(bad.message().find("f.txt"), std::string_view::npos);
    EXPECT_NE(bad.message().find("expected " + good), std::string_view::npos);
    EXPECT_NE(bad.message().find("got "), std::string_view::npos);

    EXPECT_EQ(verify_file(dir / "f.txt", "abc").code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(verify_file(dir / "f.txt", std::string(64, 'g')).code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(verify_file(dir / "missing", good).code(), ErrorCode::kNotFound);
}

TEST(VerifyFile, EmptyFile) {
    const TempDir dir;
    write_text(dir / "empty", "");
    EXPECT_TRUE(verify_file(dir / "empty",
                            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
                    .ok());
}

constexpr const char* kAbc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
constexpr const char* kRev = "c1899de289a04d12100db370d81485cdf75e47ca";

std::string manifest_json(std::string_view files) {
    return std::string(R"({"repo":"org/model","revision":")") + kRev + R"(","files":)" +
           std::string(files) + "}";
}

TEST(ModelManifest, ParseAndVerify) {
    const auto m = parse_model_manifest(manifest_json(
        std::string(R"([{"path":"sub/a.txt","sha256":")") + kAbc + R"(","size":3}])"));
    ASSERT_TRUE(m.ok()) << m.status().to_string();
    EXPECT_EQ(m->repo, "org/model");
    EXPECT_EQ(m->revision, kRev);
    ASSERT_EQ(m->files.size(), 1U);
    EXPECT_EQ(m->files[0].path, "sub/a.txt");
    EXPECT_EQ(m->files[0].size, 3U);

    const TempDir dir;
    std::filesystem::create_directories(dir / "sub");
    write_text(dir / "sub/a.txt", "abc");
    EXPECT_TRUE(verify_model_files(dir.path(), *m).ok());

    write_text(dir / "sub/a.txt", "abcd");
    const ulie::Status size_bad = verify_model_files(dir.path(), *m);
    EXPECT_EQ(size_bad.code(), ErrorCode::kInvalidArgument);
    EXPECT_NE(size_bad.message().find("size 4, expected 3"), std::string_view::npos)
        << size_bad.to_string();

    write_text(dir / "sub/a.txt", "abd");
    const ulie::Status hash_bad = verify_model_files(dir.path(), *m);
    EXPECT_NE(hash_bad.message().find("SHA-256 mismatch"), std::string_view::npos)
        << hash_bad.to_string();

    std::filesystem::remove(dir / "sub/a.txt");
    EXPECT_EQ(verify_model_files(dir.path(), *m).code(), ErrorCode::kNotFound);
}

TEST(ModelManifest, StrictParse) {
    const std::string file = std::string(R"({"path":"a","sha256":")") + kAbc + R"(","size":3})";

    struct Case {
        const char* label;
        std::string text;
        const char* message;
    };

    const std::vector<Case> cases = {
        {"bad JSON", "{", "invalid JSON"},
        {"short revision", R"({"repo":"r","revision":"main","files":[]})",
         "revision must be a full 40-digit commit hash"},
        {"missing repo", std::string(R"({"revision":")") + kRev + R"(","files":[]})",
         "missing repo"},
        {"unknown key", manifest_json("[]").insert(1, R"("x":1,)"), "unknown key \"x\""},
        {"duplicate key", manifest_json("[]").insert(1, R"("repo":"a",)"), "duplicate key"},
        {"bad digest", manifest_json(R"([{"path":"a","sha256":"xyz","size":1}])"),
         "sha256 must be 64"},
        {"dotdot path",
         manifest_json(std::string(R"([{"path":"../a","sha256":")") + kAbc + R"(","size":3}])"),
         "unsafe path"},
        {"absolute path",
         manifest_json(std::string(R"([{"path":"/a","sha256":")") + kAbc + R"(","size":3}])"),
         "unsafe path"},
        {"negative size",
         manifest_json(std::string(R"([{"path":"a","sha256":")") + kAbc + R"(","size":-3}])"),
         "size must be a non-negative integer"},
        {"duplicate file", manifest_json("[" + file + "," + file + "]"), "listed twice"},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.label);
        const auto m = parse_model_manifest(c.text);
        ASSERT_FALSE(m.ok());
        EXPECT_EQ(m.status().code(), ErrorCode::kParseError) << m.status().to_string();
        EXPECT_NE(m.status().message().find(c.message), std::string_view::npos)
            << "got: " << m.status().to_string() << "\nwant substring: " << c.message;
    }
}

// The manifest shipped for Qwen3-0.6B parses (the real hash check is in the integration test).
TEST(ModelManifest, ShippedQwen3ManifestParses) {
    const auto m = ulie::loader::read_model_manifest(std::filesystem::path(ULIE_SOURCE_DIR) /
                                                     "src/models/manifests/qwen3-0.6b.json");
    ASSERT_TRUE(m.ok()) << m.status().to_string();
    EXPECT_EQ(m->repo, "Qwen/Qwen3-0.6B");
    EXPECT_EQ(m->revision.size(), 40U);
    bool has_weights = false;
    for (const auto& f : m->files) {
        has_weights = has_weights || f.path == "model.safetensors";
    }
    EXPECT_TRUE(has_weights);
}

}  // namespace
