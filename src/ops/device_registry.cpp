// SPDX-License-Identifier: Apache-2.0
// device_registry.cpp: runs the backend probes and logs what each one found, once.

#include "device_registry.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "ops/device.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::ops {

namespace {

constexpr std::string_view kModule = "device";

}  // namespace

DeviceRegistry DeviceRegistry::create(std::span<const DeviceProbe> probes, Logger* logger) {
    DeviceRegistry registry;
    for (const DeviceProbe& probe : probes) {
        BackendReport report;
        report.backend = std::string(probe.backend);
        Result<ProbeResult> found = probe.probe != nullptr
                                        ? probe.probe()
                                        : Result<ProbeResult>(Status::internal("probe is null"));
        if (!found.ok()) {
            report.note = std::string(found.status().message());
            if (logger != nullptr) {
                logger->warn(kModule, "backend unavailable; continuing without it",
                             {{"backend", report.backend}, {"reason", report.note}});
            }
            registry.backends_.push_back(std::move(report));
            continue;
        }
        report.available = true;
        report.devices = found->devices.size();
        report.note = std::move(found->note);
        if (logger != nullptr) {
            if (report.devices == 0) {
                logger->info(kModule, "backend has no devices",
                             {{"backend", report.backend}, {"reason", report.note}});
            }
            for (const std::unique_ptr<Device>& d : found->devices) {
                const DeviceCaps& c = d->caps();
                logger->info(kModule, "device found",
                             {{"device", d->id()},
                              {"name", c.name},
                              {"arch", c.arch},
                              {"warp_size", static_cast<int64_t>(c.warp_size)},
                              {"mem_total", static_cast<int64_t>(c.mem_total)},
                              {"compute_units", static_cast<int64_t>(c.compute_units)}});
            }
        }
        for (std::unique_ptr<Device>& d : found->devices) {
            registry.devices_.push_back(std::move(d));
        }
        registry.backends_.push_back(std::move(report));
    }
    return registry;
}

Device* DeviceRegistry::find(std::string_view id) const noexcept {
    for (const std::unique_ptr<Device>& d : devices_) {
        if (d->id() == id) {
            return d.get();
        }
    }
    return nullptr;
}

}  // namespace ulie::ops
