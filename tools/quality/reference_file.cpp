// SPDX-License-Identifier: Apache-2.0
// Not written yet: the tests come first (T50).
#include "reference_file.h"

namespace ulie::quality {

Status check_plan(const ChunkPlan&) {
    return {};
}

Result<ReferenceWriter> ReferenceWriter::create(const std::filesystem::path&) {
    return ReferenceWriter();
}

ReferenceWriter::~ReferenceWriter() = default;

Status ReferenceWriter::add(const HeadRow&, const RowFacts&) {
    return {};
}

Status ReferenceWriter::finish(const ChunkPlan&, const nlohmann::json&) {
    return {};
}

Result<ReferenceFile> ReferenceFile::open(const std::filesystem::path&) {
    return Status(ErrorCode::kInternal, "not written yet");
}

HeadRow ReferenceFile::row(std::size_t) const {
    return {};
}

}  // namespace ulie::quality
