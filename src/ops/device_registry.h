// SPDX-License-Identifier: Apache-2.0
// ops/device_registry.h: DeviceRegistry, the devices this process can use: the CPU always, plus
// the GPUs of each backend built in whose driver is present.
#pragma once

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ops/device.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::ops {

// What one backend found.
struct ProbeResult {
    std::vector<std::unique_ptr<Device>> devices;
    std::string note;  // why there are none ("no NVIDIA driver found"); "" otherwise
};

// A backend's device discovery. A probe never aborts: a missing driver or runtime is an OK result
// with no devices and a note; an unexpected driver error is a non-OK Status.
struct DeviceProbe {
    // "cpu", "cuda", "hip". {}: GCC field warning.
    std::string_view backend{};  // NOLINT(readability-redundant-member-init)
    Result<ProbeResult> (*probe)() = nullptr;
};

// One line per probe, for logs and `ulie doctor`.
struct BackendReport {
    std::string backend;
    bool available = false;  // the probe ran without error (it may still have found no device)
    size_t devices = 0;
    std::string note;  // the probe's note, or the error message
};

class DeviceRegistry {
public:
    // Runs every probe in order and keeps the devices found. Never fails: a probe error or a
    // backend with no device is logged once (warn or info) and the others go on (D23).
    static DeviceRegistry create(std::span<const DeviceProbe> probes, Logger* logger);

    [[nodiscard]] std::span<const std::unique_ptr<Device>> devices() const noexcept {
        return devices_;
    }

    [[nodiscard]] std::span<const BackendReport> backends() const noexcept { return backends_; }

    // The device with this id ("cpu", "cuda:0"), or nullptr.
    [[nodiscard]] Device* find(std::string_view id) const noexcept;

private:
    std::vector<std::unique_ptr<Device>> devices_;
    std::vector<BackendReport> backends_;
};

}  // namespace ulie::ops
