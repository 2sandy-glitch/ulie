// SPDX-License-Identifier: Apache-2.0
// tools/quality/quality.h: the two passes of the quality report (T50). The reference model writes
// its distributions to a file; later the candidate reads the same tokens and is scored against it.
// Task-level scores (maths and coding problems, #58) would be a third pass next to these two.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "device_model.h"
#include "reference_file.h"
#include "report.h"
#include "ulie/status.h"

namespace ulie::quality {

// Cuts `chunks` pieces out of a tokenised text (0: as many as fit), spread evenly over all of it
// and never overlapping. `prefix` (BOS, for the models that have one) starts every chunk and
// counts towards chunk_tokens. kInvalidArgument when the text is too short.
Result<ChunkPlan> cut_text(std::span<const int32_t> text, std::span<const int32_t> prefix,
                           std::size_t vocab, std::size_t chunk_tokens, std::size_t first_scored,
                           std::size_t chunks);

using Progress = std::function<void(std::size_t chunks_done, std::size_t chunks)>;

// Runs `model` over the plan and writes the reference file. `text` describes the text, `label` the
// machine; `rest_mass` as in keep_head().
Status write_reference(DeviceModel& model, const ChunkPlan& plan, std::size_t batch,
                       double rest_mass, const nlohmann::json& text, const std::string& label,
                       const std::filesystem::path& path, const Progress& progress = {});

// Scores `model` against the reference, one PositionScore per scored position.
// kInvalidArgument when the two are not the same architecture and size.
Result<std::vector<PositionScore>> compare(DeviceModel& model, const ReferenceFile& reference,
                                           std::size_t batch, const Progress& progress = {});

// The whole report: both models, the text and settings, and the numbers.
nlohmann::json make_report(const DeviceModel& model, const ReferenceFile& reference,
                           const Summary& summary, const std::string& label);

}  // namespace ulie::quality
