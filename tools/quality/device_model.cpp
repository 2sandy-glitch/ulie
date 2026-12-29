// SPDX-License-Identifier: Apache-2.0
// Not written yet: the tests come first (T50).
#include "device_model.h"

namespace ulie::quality {

Result<std::unique_ptr<DeviceModel>> DeviceModel::load(const DeviceModelOptions&) {
    return Status(ErrorCode::kInternal, "not written yet");
}

Result<nlohmann::json> describe_model(const std::filesystem::path&, const std::string&,
                                      const models::ModelConfig&) {
    return Status(ErrorCode::kInternal, "not written yet");
}

Status for_each_row(DeviceModel&, const ChunkPlan&, std::size_t, const RowFn&,
                    const std::function<void(std::size_t)>&) {
    return Status(ErrorCode::kInternal, "not written yet");
}

}  // namespace ulie::quality
