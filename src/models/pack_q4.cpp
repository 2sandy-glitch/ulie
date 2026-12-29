// SPDX-License-Identifier: Apache-2.0
// pack_q4.cpp: INT4 weights of a checkpoint to the packed layout of the GPU kernels (RFC-0008).

#include "pack_q4.h"

#include "int4_weights.h"
#include "ulie/status.h"

namespace ulie::models {

Result<PackedQ4> pack_q4(Int4Weights w) {
    return Status::internal(w.name + ": pack_q4 is not written yet");
}

}  // namespace ulie::models
