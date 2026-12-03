// SPDX-License-Identifier: Apache-2.0
// gpu_stub.h: entry points of the T01 GPU stub; no vendor headers, so any target may include it.
#pragma once

namespace ulie::gpu {

// Runs one trivial kernel. Returns 0 on success and 1 on any GPU error. T01 only builds it.
int stub_launch();

// "CUDA" or "HIP": the backend this library was compiled for.
const char* backend_name();

}  // namespace ulie::gpu
