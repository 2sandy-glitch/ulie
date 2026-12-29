// SPDX-License-Identifier: Apache-2.0
// Not written yet: the tests come first (T50).
#include "quality.h"

namespace ulie::quality {

Result<ChunkPlan> cut_text(std::span<const int32_t>, std::span<const int32_t>, std::size_t,
                           std::size_t, std::size_t, std::size_t) {
    return Status(ErrorCode::kInternal, "not written yet");
}

Status write_reference(DeviceModel&, const ChunkPlan&, std::size_t, double, const nlohmann::json&,
                       const std::string&, const std::filesystem::path&, const Progress&) {
    return Status(ErrorCode::kInternal, "not written yet");
}

Result<std::vector<PositionScore>> compare(DeviceModel&, const ReferenceFile&, std::size_t,
                                           const Progress&) {
    return Status(ErrorCode::kInternal, "not written yet");
}

nlohmann::json make_report(const DeviceModel&, const ReferenceFile&, const Summary&,
                           const std::string&) {
    return {};
}

}  // namespace ulie::quality
