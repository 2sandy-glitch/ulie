// SPDX-License-Identifier: Apache-2.0
// gpu_arch_caps.cpp: the GPU architecture tables.
//
// Sources (vendor documentation; rows checked against them on 2026-12-01, not on hardware):
// - NVIDIA CUDA C++ Programming Guide, "Compute Capabilities" (feature support per compute
//   capability) and the PTX ISA, "Warp Level Matrix Multiply-Accumulate Instructions": mma with
//   .f16 needs sm_70+ (Volta) / sm_75 for the m16n8k8 shapes ULIE uses, .bf16 needs sm_80,
//   .e4m3/.e5m2 (FP8) needs sm_89; dp4a (INT8 dot) needs sm_61.
// - LLVM "User Guide for AMDGPU Backend" (AMDGPUUsage), processor table: wavefront size 64 on
//   GFX9 (CDNA), 32 by default on GFX10+ (RDNA, which HIP compiles as wave32); dot-insts features.
// - AMD ROCm "Data types and precision support" page and the CDNA3, RDNA3 and RDNA4 ISA guides:
//   MFMA on CDNA (BF16 on gfx90a and later, FP8 FNUZ on gfx94x, OCP FP8 on gfx950), WMMA on RDNA3
//   and RDNA3.5 (FP16, BF16, INT8; no FP8), WMMA with FP8 on RDNA4 (gfx12).
// Unknown architectures get no flags, so nothing fast is chosen for them by mistake (D23).

#include "gpu_arch_caps.h"

#include <array>
#include <string>
#include <string_view>

#include "ops/device.h"

namespace ulie::ops {

namespace {

struct CudaRow {
    int cc = 0;  // major * 10 + minor: the first compute capability of the row
    GpuArchCaps caps;
};

// Ascending by cc. ULIE targets sm_75 and newer (CUDA 13 dropped older archs; D23).
constexpr std::array<CudaRow, 10> kCudaRows = {{
    {.cc = 0, .caps = {.family = "pre-Pascal", .known = true}},
    {.cc = 60, .caps = {.family = "Pascal", .fp16 = true, .known = true}},
    {.cc = 61, .caps = {.family = "Pascal", .fp16 = true, .int8_dot = true, .known = true}},
    {.cc = 70,
     .caps =
         {.family = "Volta", .fp16 = true, .int8_dot = true, .tensor_cores = true, .known = true}},
    {.cc = 75,
     .caps =
         {.family = "Turing", .fp16 = true, .int8_dot = true, .tensor_cores = true, .known = true}},
    {.cc = 80,
     .caps = {.family = "Ampere",
              .fp16 = true,
              .bf16 = true,
              .int8_dot = true,
              .tensor_cores = true,
              .known = true}},
    {.cc = 89,
     .caps = {.family = "Ada",
              .fp16 = true,
              .bf16 = true,
              .int8_dot = true,
              .fp8 = true,
              .tensor_cores = true,
              .known = true}},
    {.cc = 90,
     .caps = {.family = "Hopper",
              .fp16 = true,
              .bf16 = true,
              .int8_dot = true,
              .fp8 = true,
              .tensor_cores = true,
              .known = true}},
    {.cc = 100,
     .caps = {.family = "Blackwell",
              .fp16 = true,
              .bf16 = true,
              .int8_dot = true,
              .fp8 = true,
              .tensor_cores = true,
              .known = true}},
    {.cc = 120,
     .caps = {.family = "Blackwell",
              .fp16 = true,
              .bf16 = true,
              .int8_dot = true,
              .fp8 = true,
              .tensor_cores = true,
              .known = true}},
}};

struct HipRow {
    std::string_view name;  // exact base arch, or a prefix when prefix is true
    bool prefix = false;
    GpuArchCaps caps;
};

constexpr GpuArchCaps kCdna2{.family = "CDNA2",
                             .warp_size = 64,
                             .fp16 = true,
                             .bf16 = true,
                             .int8_dot = true,
                             .tensor_cores = true,
                             .known = true};
constexpr GpuArchCaps kCdna3{.family = "CDNA3",
                             .warp_size = 64,
                             .fp16 = true,
                             .bf16 = true,
                             .int8_dot = true,
                             .fp8 = true,
                             .tensor_cores = true,
                             .known = true};
constexpr GpuArchCaps kRdna3{.family = "RDNA3",
                             .warp_size = 32,
                             .fp16 = true,
                             .bf16 = true,
                             .int8_dot = true,
                             .tensor_cores = true,
                             .known = true};
constexpr GpuArchCaps kRdna35{.family = "RDNA3.5",
                              .warp_size = 32,
                              .fp16 = true,
                              .bf16 = true,
                              .int8_dot = true,
                              .tensor_cores = true,
                              .known = true};
constexpr GpuArchCaps kRdna4{.family = "RDNA4",
                             .warp_size = 32,
                             .fp16 = true,
                             .bf16 = true,
                             .int8_dot = true,
                             .fp8 = true,
                             .tensor_cores = true,
                             .known = true};

constexpr GpuArchCaps with_target(GpuArchCaps caps) {
    caps.ulie_target = true;
    return caps;
}

// Exact rows first; prefix rows last, longest prefix first.
constexpr std::array<HipRow, 19> kHipRows = {{
    {.name = "gfx906",
     .caps = {.family = "GCN5", .warp_size = 64, .fp16 = true, .int8_dot = true, .known = true}},
    {.name = "gfx908",
     .caps = {.family = "CDNA1",
              .warp_size = 64,
              .fp16 = true,
              .bf16 = true,
              .int8_dot = true,
              .tensor_cores = true,
              .known = true}},
    {.name = "gfx90a", .caps = with_target(kCdna2)},
    {.name = "gfx940", .caps = kCdna3},
    {.name = "gfx941", .caps = kCdna3},
    {.name = "gfx942", .caps = with_target(kCdna3)},
    {.name = "gfx950",
     .caps = {.family = "CDNA4",
              .warp_size = 64,
              .fp16 = true,
              .bf16 = true,
              .int8_dot = true,
              .fp8 = true,
              .tensor_cores = true,
              .known = true}},
    {.name = "gfx1030",
     .caps = {.family = "RDNA2",
              .warp_size = 32,
              .fp16 = true,
              .int8_dot = true,
              .ulie_target = true,
              .known = true}},
    {.name = "gfx1100", .caps = with_target(kRdna3)},
    {.name = "gfx1101", .caps = kRdna3},
    {.name = "gfx1102", .caps = kRdna3},
    {.name = "gfx1150", .caps = kRdna35},
    {.name = "gfx1151", .caps = with_target(kRdna35)},
    {.name = "gfx1200", .caps = kRdna4},
    {.name = "gfx1201", .caps = kRdna4},
    // Families without an exact row: warp size only, plus FP16, which every one of them has.
    {.name = "gfx12", .prefix = true, .caps = {.family = "RDNA4", .warp_size = 32, .fp16 = true}},
    {.name = "gfx11", .prefix = true, .caps = {.family = "RDNA3", .warp_size = 32, .fp16 = true}},
    {.name = "gfx10", .prefix = true, .caps = {.family = "RDNA", .warp_size = 32, .fp16 = true}},
    {.name = "gfx9", .prefix = true, .caps = {.family = "GCN5", .warp_size = 64, .fp16 = true}},
}};

}  // namespace

GpuArchCaps cuda_arch_caps(int major, int minor) noexcept {
    const int cc = (major * 10) + minor;
    GpuArchCaps caps;
    for (const CudaRow& row : kCudaRows) {
        if (row.cc <= cc) {
            caps = row.caps;
        }
    }
    // A newer minor inside a family keeps its family's flags, but only the exact compute
    // capabilities ULIE compiles for are targets.
    constexpr std::array<int, 7> kTargets = {75, 80, 86, 89, 90, 100, 120};
    caps.ulie_target = false;
    for (const int target : kTargets) {
        caps.ulie_target = caps.ulie_target || target == cc;
    }
    return caps;
}

std::string_view hip_base_arch(std::string_view gcn_arch_name) noexcept {
    return gcn_arch_name.substr(0, gcn_arch_name.find(':'));
}

GpuArchCaps hip_arch_caps(std::string_view gcn_arch_name) noexcept {
    const std::string_view arch = hip_base_arch(gcn_arch_name);
    for (const HipRow& row : kHipRows) {
        if (row.prefix ? arch.starts_with(row.name) : arch == row.name) {
            return row.caps;
        }
    }
    return {};
}

DeviceCaps gpu_device_caps(DeviceKind kind, const GpuProps& props) {
    const bool hip = kind == DeviceKind::kHip;
    const GpuArchCaps arch =
        hip ? hip_arch_caps(props.gcn_arch_name) : cuda_arch_caps(props.cc_major, props.cc_minor);
    DeviceCaps c;
    c.kind = kind;
    c.vendor = hip ? "AMD" : "NVIDIA";
    c.name = props.name;
    c.arch = hip ? std::string(hip_base_arch(props.gcn_arch_name))
                 : "sm_" + std::to_string(props.cc_major) + std::to_string(props.cc_minor);
    c.family = std::string(arch.family);
    c.cc_major = props.cc_major;
    c.cc_minor = props.cc_minor;
    c.warp_size = props.warp_size;
    c.compute_units = props.multiprocessors;
    c.mem_total = props.mem_total;
    c.mem_free = props.mem_free;
    c.smem_per_block = props.smem_per_block;
    c.fp16 = arch.fp16;
    c.bf16 = arch.bf16;
    c.int8_dot = arch.int8_dot;
    c.fp8 = arch.fp8;
    c.tensor_cores = arch.tensor_cores;
    c.ulie_target = arch.ulie_target;
    c.code_for_device = props.code_for_device;
    c.warp_matches = arch.warp_size == props.warp_size;
    c.driver_version = format_gpu_version(kind, props.driver_version);
    c.runtime_version = format_gpu_version(kind, props.runtime_version);
    c.pci_bus_id = props.pci_bus_id;

    // Checks in order of importance; the first failing one is the note.
    if (!c.warp_matches) {
        c.note = "device warp size " + std::to_string(props.warp_size) + " differs from the " +
                 std::to_string(arch.warp_size) + " ULIE compiles for " + c.arch +
                 " (ULIE_WARP, D31)";
    } else if (!props.code_for_device) {
        c.note = "this binary has no code for " + c.arch +
                 (hip ? std::string(" (build with CMAKE_HIP_ARCHITECTURES including it)")
                      : std::string(" and no PTX it can JIT (rebuild with this target)"));
    } else if (!arch.ulie_target) {
        c.note = c.arch + " is not in ULIE's tested target list (D23); it may work but is untested";
    }
    return c;
}

std::string format_gpu_version(DeviceKind kind, int version) {
    if (version <= 0) {
        return {};
    }
    if (kind == DeviceKind::kHip) {
        return std::to_string(version / 10000000) + "." + std::to_string((version / 100000) % 100) +
               "." + std::to_string(version % 100000);
    }
    return std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
}

}  // namespace ulie::ops
