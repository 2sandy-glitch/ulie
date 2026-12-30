// SPDX-License-Identifier: Apache-2.0
// reference_file_test.cpp: a saved reference comes back bit for bit, and a damaged, foreign or
// inconsistent file is refused (T50).

#include "reference_file.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "loader_test_util.h"

namespace {

using ulie::ErrorCode;
using ulie::Status;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::write_text;
using ulie::quality::ChunkPlan;
using ulie::quality::HeadRow;
using ulie::quality::ReferenceFile;
using ulie::quality::ReferenceWriter;
using ulie::quality::RowFacts;

// Two chunks of 4 tokens, the last 2 of each scored, vocabulary 10.
ChunkPlan plan() {
    return {.vocab = 10, .chunk_tokens = 4, .first_scored = 2, .tokens = {1, 2, 3, 4, 5, 6, 7, 8}};
}

const std::vector<HeadRow> kRows = {
    {.ids = {3}, .logprobs = {-0.1F}, .rest = -2.35F},
    {.ids = {0, 4, 9}, .logprobs = {-1.0F, -1.5F, -2.0F}, .rest = -1.1F},
    {.ids = {2, 3}, .logprobs = {-0.5F, -1.25F}, .rest = -3.0F},
    {.ids = {9}, .logprobs = {-0.01F}, .rest = -4.6F}};

Status write(const std::filesystem::path& path, const std::vector<HeadRow>& rows,
             const ChunkPlan& p) {
    ULIE_ASSIGN_OR_RETURN(ReferenceWriter w, ReferenceWriter::create(path));
    for (std::size_t i = 0; i < rows.size(); ++i) {
        ULIE_RETURN_IF_ERROR(w.add(rows[i], {.top1 = rows[i].ids[0],
                                             .top2_gap = 0.5F * static_cast<float>(i),
                                             .next_logprob = -1.0F}));
    }
    return w.finish(p, {{"model", "m"}});
}

std::string slurp(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

TEST(ReferenceFile, RoundTrip) {
    const TempDir dir;
    const auto path = dir / "ref.safetensors";
    ASSERT_TRUE(write(path, kRows, plan()).ok());
    const auto f = ReferenceFile::open(path);
    ASSERT_TRUE(f.ok()) << f.status().to_string();
    EXPECT_EQ(f->plan().tokens, plan().tokens);
    EXPECT_EQ(f->plan().chunks(), 2U);
    EXPECT_EQ(f->plan().positions(), 4U);
    EXPECT_EQ(f->about()["model"], "m");
    EXPECT_EQ(f->kept_tokens(), 7U);
    for (std::size_t i = 0; i < kRows.size(); ++i) {
        EXPECT_EQ(f->row(i).ids, kRows[i].ids);
        EXPECT_EQ(f->row(i).logprobs, kRows[i].logprobs);
        EXPECT_EQ(f->row(i).rest, kRows[i].rest);
        EXPECT_EQ(f->facts(i).top1, kRows[i].ids[0]);
        EXPECT_EQ(f->facts(i).top2_gap, 0.5F * static_cast<float>(i));
    }
    EXPECT_FALSE(std::filesystem::exists(dir / "ref.safetensors.tmp"));
}

TEST(ReferenceFile, EveryCutAndEveryFlippedByteOfTheDataIsRefused) {
    const TempDir dir;
    const auto path = dir / "ref.safetensors";
    ASSERT_TRUE(write(path, kRows, plan()).ok());
    ASSERT_TRUE(ReferenceFile::open(path).ok());
    const std::string good = slurp(path);
    const auto bad = dir / "bad.safetensors";
    for (std::size_t size = 0; size < good.size(); size += size < 4000 ? 499 : 1) {
        write_text(bad, good.substr(0, size));
        EXPECT_FALSE(ReferenceFile::open(bad).ok()) << "cut to " << size;
    }
    for (std::size_t i = 4096; i < good.size(); ++i) {
        std::string text = good;
        text[i] = static_cast<char>(text[i] ^ 1);
        write_text(bad, text);
        const auto f = ReferenceFile::open(bad);
        ASSERT_FALSE(f.ok()) << "byte " << i;
        EXPECT_NE(f.status().message().find("digest"), std::string_view::npos);
    }
}

TEST(ReferenceFile, ForeignFilesAreRefused) {
    const TempDir dir;
    EXPECT_EQ(ReferenceFile::open(dir / "none.safetensors").status().code(), ErrorCode::kNotFound);
    write_text(dir / "text.safetensors", "not a reference");
    EXPECT_FALSE(ReferenceFile::open(dir / "text.safetensors").ok());
    ulie::loader::testing::write_file(
        dir / "model.safetensors",
        ulie::loader::testing::valid_file({{"model.norm.weight", "F32", {4}, 16}}));
    const auto f = ReferenceFile::open(dir / "model.safetensors");
    ASSERT_FALSE(f.ok());
    EXPECT_NE(f.status().message().find("not a usable reference"), std::string_view::npos);
}

// Files with an honest digest whose numbers do not fit together: a writer's bug, not damage.
TEST(ReferenceFile, InconsistentContentsAreRefused) {
    const TempDir dir;
    const auto path = dir / "ref.safetensors";
    const auto refused = [&](std::vector<HeadRow> rows) {
        const Status written = write(path, rows, plan());
        return written.ok() && !ReferenceFile::open(path).ok();
    };
    std::vector<HeadRow> rows = kRows;
    ASSERT_FALSE(refused(rows));
    rows[1].ids = {0, 4, 10};  // outside the vocabulary
    EXPECT_TRUE(refused(rows));
    rows[1].ids = {4, 0, 9};  // not ascending
    EXPECT_TRUE(refused(rows));
    rows = kRows;
    rows[2].logprobs[0] = std::nanf("");
    EXPECT_TRUE(refused(rows));
}

TEST(ReferenceFile, UnfinishedOrMismatchedRunsLeaveNoFile) {
    const TempDir dir;
    const auto path = dir / "ref.safetensors";
    EXPECT_EQ(write(path, {kRows[0]}, plan()).code(), ErrorCode::kInvalidArgument);
    ChunkPlan p = plan();
    p.tokens[3] = 10;
    EXPECT_EQ(write(path, kRows, p).code(), ErrorCode::kInvalidArgument);
    p = plan();
    p.first_scored = 4;
    EXPECT_EQ(write(path, kRows, p).code(), ErrorCode::kInvalidArgument);
    EXPECT_TRUE(std::filesystem::is_empty(dir.path()));
    EXPECT_EQ(ReferenceWriter::create(dir / "no-folder/ref").status().code(), ErrorCode::kIoError);
}

}  // namespace
