// SPDX-License-Identifier: Apache-2.0
// tools/quality/reference_file.h: the reference model's pass, saved so that the quantised model can
// be compared later, alone on the card or on another machine (T50).
//
// The file is a safetensors file, read back through ULIE's strict reader:
//   rows          int32 [kept, 2]        per kept token: its id, and the bits of its FP32 logprob
//   row_len       int32 [positions]      kept tokens of each position
//   rest          f32   [positions]      log-probability of all other tokens together
//   top1          int32 [positions]      the reference's most likely token
//   top2_gap      f32   [positions]      its lead over the second, in logits
//   next_logprob  f32   [positions]      log-probability of the token that comes next in the text
//   tokens        int32 [chunks, chunk]  the token ids both models read
//   about         int8  [bytes]          JSON: format, sizes, model, text, settings, machine
//   sha256        int8  [64]             digest of all the data before it, in hex
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "divergence.h"
#include "integrity/sha256.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace ulie::quality {

inline constexpr int kReferenceFormat = 1;

// How the text is cut. Every chunk is read as a sequence of its own. The tokens before
// `first_scored` are context only, so no score comes from a nearly empty context.
struct ChunkPlan {
    std::size_t vocab = 0;
    std::size_t chunk_tokens = 0;
    std::size_t first_scored = 0;  // the first token of a chunk that is predicted, >= 1
    std::vector<int32_t> tokens;   // [chunks, chunk_tokens]

    [[nodiscard]] std::size_t chunks() const { return tokens.size() / chunk_tokens; }

    [[nodiscard]] std::size_t scored_per_chunk() const { return chunk_tokens - first_scored; }

    [[nodiscard]] std::size_t positions() const { return chunks() * scored_per_chunk(); }

    [[nodiscard]] std::span<const int32_t> chunk(std::size_t c) const {
        return std::span(tokens).subspan(c * chunk_tokens, chunk_tokens);
    }
};

// kInvalidArgument for sizes that do not fit together or a token id outside the vocabulary.
Status check_plan(const ChunkPlan& plan);

// Writes a reference position by position, so memory does not grow with the run. The file gets its
// name only in finish(); an unfinished one leaves nothing behind.
class ReferenceWriter {
public:
    static Result<ReferenceWriter> create(const std::filesystem::path& path);
    ReferenceWriter(ReferenceWriter&&) = default;
    ReferenceWriter& operator=(ReferenceWriter&&) = delete;
    ReferenceWriter(const ReferenceWriter&) = delete;
    ReferenceWriter& operator=(const ReferenceWriter&) = delete;
    ~ReferenceWriter();

    Status add(const HeadRow& row, const RowFacts& facts);

    // `about` describes the run and is copied into every report made with this file.
    // kInvalidArgument when the number of add() calls is not plan.positions().
    Status finish(const ChunkPlan& plan, const nlohmann::json& about);

private:
    ReferenceWriter() = default;
    void put(std::span<const std::byte> bytes);

    std::filesystem::path path_;
    std::filesystem::path tmp_;
    std::ofstream out_;
    loader::detail::Sha256 sha_;
    std::vector<int32_t> row_len_;
    std::vector<int32_t> top1_;
    std::vector<float> rest_;
    std::vector<float> top2_gap_;
    std::vector<float> next_logprob_;
    std::size_t kept_ = 0;
};

class ReferenceFile {
public:
    // Reads and checks a whole file. kNotFound; kParseError for a file that is not a reference, is
    // cut short, has another format number, or whose digest does not match its contents.
    static Result<ReferenceFile> open(const std::filesystem::path& path);

    [[nodiscard]] const ChunkPlan& plan() const { return plan_; }

    [[nodiscard]] const nlohmann::json& about() const { return about_; }

    [[nodiscard]] const std::string& sha256() const { return sha256_; }

    [[nodiscard]] std::size_t kept_tokens() const { return row_begin_.back(); }

    [[nodiscard]] RowFacts facts(std::size_t position) const {
        return {.top1 = top1_[position],
                .top2_gap = top2_gap_[position],
                .next_logprob = next_logprob_[position]};
    }

    [[nodiscard]] HeadRow row(std::size_t position) const;

private:
    ReferenceFile() = default;

    std::unique_ptr<loader::WeightSource> file_;
    std::span<const std::byte> rows_;     // in file_
    std::vector<std::size_t> row_begin_;  // positions + 1
    std::vector<int32_t> top1_;
    std::vector<float> rest_;
    std::vector<float> top2_gap_;
    std::vector<float> next_logprob_;
    ChunkPlan plan_;
    nlohmann::json about_;
    std::string sha256_;
};

}  // namespace ulie::quality
