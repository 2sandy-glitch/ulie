// SPDX-License-Identifier: Apache-2.0
// weight_source.cpp: WeightSource factories; each format's reader lives in its own file.

#include <filesystem>
#include <memory>

#include "safetensors/safetensors_weights.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace ulie::loader {

Result<std::unique_ptr<WeightSource>> WeightSource::open_safetensors(
    const std::filesystem::path& path, const OpenOptions& options) {
    return detail::SafetensorsWeights::open(path, options);
}

}  // namespace ulie::loader
