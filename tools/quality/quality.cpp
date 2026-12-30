// SPDX-License-Identifier: Apache-2.0
// quality.cpp: cutting the text, the reference pass and the comparison pass.

#include "quality.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "divergence.h"
#include "testkit/results.h"

namespace ulie::quality {

using nlohmann::json;

Result<ChunkPlan> cut_text(std::span<const int32_t> text, std::span<const int32_t> prefix,
                           std::size_t vocab, std::size_t chunk_tokens, std::size_t first_scored,
                           std::size_t chunks) {
    if (chunk_tokens <= prefix.size()) {
        return Status::invalid_argument("the chunks are too short");
    }
    const std::size_t body = chunk_tokens - prefix.size();
    const std::size_t fit = text.size() / body;
    if (chunks == 0) {
        chunks = fit;
    }
    if (fit == 0 || chunks > fit) {
        return Status::invalid_argument("the text has " + std::to_string(text.size()) +
                                        " tokens, enough for " + std::to_string(fit) +
                                        " chunks of " + std::to_string(chunk_tokens));
    }
    ChunkPlan plan{.vocab = vocab,
                   .chunk_tokens = chunk_tokens,
                   .first_scored = std::max(first_scored, prefix.size()),
                   .tokens = {}};
    plan.tokens.reserve(chunks * chunk_tokens);
    for (std::size_t c = 0; c < chunks; ++c) {
        const std::size_t start = chunks == 1 ? 0 : c * (text.size() - body) / (chunks - 1);
        const auto piece = text.subspan(start, body);
        plan.tokens.insert(plan.tokens.end(), prefix.begin(), prefix.end());
        plan.tokens.insert(plan.tokens.end(), piece.begin(), piece.end());
    }
    ULIE_RETURN_IF_ERROR(check_plan(plan));
    return plan;
}

Status write_reference(DeviceModel& model, const ChunkPlan& plan, std::size_t batch,
                       double rest_mass, const json& text, const std::string& label,
                       const std::filesystem::path& path, const Progress& progress) {
    ULIE_RETURN_IF_ERROR(check_plan(plan));
    ULIE_ASSIGN_OR_RETURN(ReferenceWriter writer, ReferenceWriter::create(path));
    std::vector<float> logprobs(plan.vocab);
    const RowFn keep = [&](std::span<const float> logits, int32_t next) -> Status {
        ULIE_RETURN_IF_ERROR(log_softmax(logits, logprobs));
        return writer.add(keep_head(logprobs, rest_mass), row_facts(logits, logprobs, next));
    };
    ULIE_RETURN_IF_ERROR(for_each_row(model, plan, batch, keep, [&](std::size_t done) {
        if (progress) {
            progress(done, plan.chunks());
        }
    }));
    json about = model.about();
    about["text"] = text;
    about["rest_mass"] = rest_mass;
    about["machine_label"] = label;
    about["created_at"] = testkit::utc_now();
    return writer.finish(plan, about);
}

Result<std::vector<PositionScore>> compare(DeviceModel& model, const ReferenceFile& reference,
                                           std::size_t batch, const Progress& progress) {
    const json shape = model.about().at("model").at("shape");
    const json wanted =
        reference.about().value("model", json::object()).value("shape", json::object());
    if (shape != wanted) {
        return Status::invalid_argument("the reference was made with another model: " +
                                        wanted.dump() + ", this one is " + shape.dump());
    }
    const ChunkPlan& plan = reference.plan();
    std::vector<PositionScore> scores;
    scores.reserve(plan.positions());
    std::vector<float> logprobs(plan.vocab);
    const RowFn score = [&](std::span<const float> logits, int32_t next) -> Status {
        ULIE_RETURN_IF_ERROR(log_softmax(logits, logprobs));
        const RowFacts ours = row_facts(logits, logprobs, next);
        const RowFacts theirs = reference.facts(scores.size());
        scores.push_back({.kl = kl_divergence(reference.row(scores.size()), logprobs),
                          .same_top1 = ours.top1 == theirs.top1,
                          .top2_gap = theirs.top2_gap,
                          .reference_logprob = theirs.next_logprob,
                          .candidate_logprob = ours.next_logprob});
        return {};
    };
    ULIE_RETURN_IF_ERROR(for_each_row(model, plan, batch, score, [&](std::size_t done) {
        if (progress) {
            progress(done, plan.chunks());
        }
    }));
    return scores;
}

json make_report(const DeviceModel& model, const ReferenceFile& reference, const Summary& summary,
                 const std::string& label) {
    json ref = reference.about();
    const json text = ref.value("text", json::object());
    ref.erase("text");
    ref["file_sha256"] = reference.sha256();
    ref["kept_tokens_per_position"] =
        static_cast<double>(reference.kept_tokens()) / static_cast<double>(summary.positions);
    json candidate = model.about();
    candidate["machine_label"] = label;
    return {{"report", "ulie-quality"},
            {"format", 1},
            {"created_at", testkit::utc_now()},
            {"text", text},
            {"chunk_tokens", reference.plan().chunk_tokens},
            {"first_scored", reference.plan().first_scored},
            {"reference", ref},
            {"candidate", candidate},
            {"result", to_json(summary)}};
}

}  // namespace ulie::quality
