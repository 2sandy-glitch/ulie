// SPDX-License-Identifier: Apache-2.0
// ops/gpu_arch_caps.h: what a GPU architecture can do, from tables keyed by the CUDA compute
// capability or the AMD gfx name. Vendor-neutral and pure, so it is tested on any CPU; the CUDA
// and HIP backends call it after reading the device properties.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "ops/device.h"

namespace ulie::ops {

// Dtype and matrix-unit support of one architecture. The tables and their sources are in
// gpu_arch_caps.cpp and docs/design/modules/backend-cuda-hip.md (As built).
struct GpuArchCaps {
    std::string_view family;    // "Turing", "Ampere", "CDNA3", "RDNA3"; "" when unknown
    uint32_t warp_size = 32;    // the wavefront size ULIE compiles for this arch (ULIE_WARP)
    bool fp16 = false;          // FP16 arithmetic
    bool bf16 = false;          // BF16 arithmetic or matrix maths
    bool int8_dot = false;      // INT8 dot product instructions
    bool fp8 = false;           // FP8 matrix maths (E4M3/E5M2; FNUZ variants on CDNA3)
    bool tensor_cores = false;  // tensor cores, MFMA or WMMA
    bool ulie_target = false;   // in ULIE's compiled target list (D23)
    bool known = false;         // false: no table row; flags are all false (conservative)
};

// NVIDIA by compute capability, e.g. (8, 6) for sm_86. The last row at or below the given
// capability applies, so a newer minor of a known major gets that major's row.
GpuArchCaps cuda_arch_caps(int major, int minor) noexcept;

// AMD by gcnArchName, e.g. "gfx90a:sramecc+:xnack-" (the :feature suffixes are ignored).
// Exact names first, then the family prefix (gfx9, gfx10, gfx11, gfx12) with conservative flags.
GpuArchCaps hip_arch_caps(std::string_view gcn_arch_name) noexcept;

// "gfx90a" from "gfx90a:sramecc+:xnack-".
std::string_view hip_base_arch(std::string_view gcn_arch_name) noexcept;

// The device properties a GPU backend reads (cudaDeviceProp / hipDeviceProp_t, cudaMemGetInfo,
// version queries), copied into a vendor-neutral struct so the mapping to DeviceCaps is tested on
// any CPU with fake values.
struct GpuProps {
    std::string name;
    int cc_major = 0;
    int cc_minor = 0;
    std::string gcn_arch_name;  // HIP only: "gfx1100", "gfx90a:sramecc+:xnack-"
    uint32_t warp_size = 0;     // what the device reports
    uint32_t multiprocessors = 0;
    uint64_t mem_total = 0;
    uint64_t mem_free = 0;
    uint64_t smem_per_block = 0;  // the opt-in maximum where the vendor has one
    int driver_version = 0;       // the raw integer the vendor API returns; 0: no driver
    int runtime_version = 0;
    std::string pci_bus_id;
    bool code_for_device = false;  // a kernel of this binary has an image for the device
};

// DeviceCaps from the properties and the arch tables. `kind` is kCuda or kHip. A device whose
// reported warp size differs from the size ULIE compiles for its arch, an arch outside ULIE's
// targets, or a device without code in this binary gets a `note` saying why it is not usable.
DeviceCaps gpu_device_caps(DeviceKind kind, const GpuProps& props);

// "13.0" from CUDA's 13000 (1000 * major + 10 * minor); "6.4.43483" from HIP's 60443483
// (major * 10000000 + minor * 100000 + patch); "" for 0 (no driver).
std::string format_gpu_version(DeviceKind kind, int version);

}  // namespace ulie::ops
