// SPDX-License-Identifier: Apache-2.0
// model_files_test.cpp: which files --model and --tokenizer stand for (RFC-0009): a folder with
// safetensors weights, or a GGUF file with a folder for its text. Nothing is guessed.

#include "models/model_files.h"

#include <filesystem>
#include <string>
#include <string_view>

#include <gtest/gtest.h>

#include "loader_test_util.h"
#include "ulie/status.h"

namespace {

namespace fs = std::filesystem;
using ulie::ErrorCode;
using ulie::Result;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::write_text;
using ulie::models::check_text_files;
using ulie::models::find_model_files;
using ulie::models::ModelFiles;
using ulie::models::WeightFormat;

// The error of a call that must fail with `code`, or "" with a test failure.
std::string error_of(const Result<ModelFiles>& files, ErrorCode code) {
    EXPECT_FALSE(files.ok());
    if (files.ok()) {
        return {};
    }
    EXPECT_EQ(files.status().code(), code) << files.status().to_string();
    return std::string(files.status().message());
}

TEST(ModelFiles, AFolderIsASafetensorsModelWithItsOwnTextFiles) {
    const TempDir dir;
    write_text(dir / "config.json", "{}");
    write_text(dir / "also-here.gguf", "GGUF");  // does not matter: nothing is picked
    const auto files = find_model_files(dir.path(), "");
    ASSERT_TRUE(files.ok()) << files.status().to_string();
    EXPECT_EQ(files->format, WeightFormat::kSafetensors);
    EXPECT_EQ(files->weights, dir.path());
    EXPECT_EQ(files->text_dir, dir.path());
    EXPECT_TRUE(check_text_files(*files).ok());  // the safetensors path has its own checks
}

TEST(ModelFiles, AFileThatStartsWithGgufIsAGgufModelWhateverItsName) {
    const TempDir dir;
    for (const std::string_view name : {"model.gguf", "weights.bin", "no-extension"}) {
        write_text(dir / name, "GGUF and more");
        const auto files = find_model_files(dir / name, "");
        ASSERT_TRUE(files.ok()) << files.status().to_string();
        EXPECT_EQ(files->format, WeightFormat::kGguf);
        EXPECT_EQ(files->weights, dir / name);
        EXPECT_EQ(files->text_dir, dir.path());  // the folder in the path
    }
}

TEST(ModelFiles, TheTokenizerFolderOfAGgufFileCanBeGiven) {
    const TempDir dir;
    write_text(dir / "model.gguf", "GGUF");
    const auto files = find_model_files(dir / "model.gguf", dir / "text");
    ASSERT_TRUE(files.ok()) << files.status().to_string();
    EXPECT_EQ(files->text_dir, dir / "text");
}

TEST(ModelFiles, AFileNameWithoutAFolderUsesTheCurrentFolder) {
    const TempDir dir;
    write_text(dir / "model.gguf", "GGUF");
    const fs::path before = fs::current_path();
    fs::current_path(dir.path());
    const auto files = find_model_files("model.gguf", "");
    fs::current_path(before);
    ASSERT_TRUE(files.ok()) << files.status().to_string();
    EXPECT_EQ(files->text_dir, ".");
}

TEST(ModelFiles, ALinkIsFollowedButItsOwnFolderHasTheText) {
    const TempDir dir;  // the Hugging Face cache: snapshots/<sha>/model.gguf -> blobs/<hash>
    fs::create_directories(dir / "blobs");
    fs::create_directories(dir / "snapshot");
    write_text(dir / "blobs/0123", "GGUF");
    std::error_code ec;
    fs::create_symlink(dir / "blobs/0123", dir / "snapshot/model.gguf", ec);
    if (ec) {
        GTEST_SKIP() << "no symbolic links here: " << ec.message();
    }
    const auto files = find_model_files(dir / "snapshot/model.gguf", "");
    ASSERT_TRUE(files.ok()) << files.status().to_string();
    EXPECT_EQ(files->text_dir, dir / "snapshot");
}

TEST(ModelFiles, ATokenizerFolderWithASafetensorsFolderIsAUsageError) {
    const TempDir dir;
    write_text(dir / "config.json", "{}");
    const std::string m =
        error_of(find_model_files(dir.path(), dir / "text"), ErrorCode::kInvalidArgument);
    EXPECT_NE(m.find("--tokenizer"), std::string::npos) << m;
    EXPECT_NE(m.find("GGUF"), std::string::npos) << m;
}

TEST(ModelFiles, AFileOfAnotherFormatIsRefused) {
    const TempDir dir;
    write_text(dir / "model.safetensors", "{}");
    write_text(dir / "short", "GG");
    write_text(dir / "empty.gguf", "");
    for (const std::string_view name : {"model.safetensors", "short", "empty.gguf"}) {
        const std::string m = error_of(find_model_files(dir / name, ""), ErrorCode::kUnsupported);
        EXPECT_NE(m.find((dir / name).string()), std::string::npos) << m;
        EXPECT_NE(m.find("does not start with \"GGUF\""), std::string::npos) << m;
    }
}

TEST(ModelFiles, AFolderOfGgufFilesListsThemAndPicksNone) {
    const TempDir dir;
    write_text(dir / "b-Q8_0.gguf", "GGUF");
    write_text(dir / "a-Q4_K_M.GGUF", "GGUF");
    write_text(dir / "notes.txt", "GGUF");
    const std::string m = error_of(find_model_files(dir.path(), ""), ErrorCode::kNotFound);
    EXPECT_NE(m.find("a-Q4_K_M.GGUF, b-Q8_0.gguf"), std::string::npos) << m;
    EXPECT_EQ(m.find("notes.txt"), std::string::npos) << m;
    EXPECT_NE(m.find("config.json"), std::string::npos) << m;
}

TEST(ModelFiles, AMissingGgufFileIsNamed) {
    const TempDir dir;
    const std::string m = error_of(find_model_files(dir / "none.gguf", ""), ErrorCode::kNotFound);
    EXPECT_NE(m.find("none.gguf: no such file"), std::string::npos) << m;
}

// A missing folder keeps the message of the safetensors loader, which names config.json.
TEST(ModelFiles, AMissingFolderIsLeftToTheSafetensorsLoader) {
    const TempDir dir;
    const auto files = find_model_files(dir / "none", "");
    ASSERT_TRUE(files.ok()) << files.status().to_string();
    EXPECT_EQ(files->format, WeightFormat::kSafetensors);
}

TEST(ModelFiles, AGgufModelNeedsATokenizerJson) {
    const TempDir dir;
    write_text(dir / "model.gguf", "GGUF");
    const auto files = find_model_files(dir / "model.gguf", "");
    ASSERT_TRUE(files.ok()) << files.status().to_string();
    const ulie::Status missing = check_text_files(*files);
    EXPECT_EQ(missing.code(), ErrorCode::kNotFound);
    const std::string m(missing.message());
    EXPECT_NE(m.find("no tokenizer.json in " + dir.path().string()), std::string::npos) << m;
    for (const std::string_view part :
         {"--tokenizer", "tokenizer_config.json", "generation_config.json", "hf download"}) {
        EXPECT_NE(m.find(part), std::string::npos) << part << ": " << m;
    }
    write_text(dir / "tokenizer.json", "{}");
    EXPECT_TRUE(check_text_files(*files).ok());  // the only file that must exist
}

}  // namespace
