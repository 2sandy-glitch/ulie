// SPDX-License-Identifier: Apache-2.0
// op_kind.cpp: names of the ops.

#include "op_kind.h"

#include <string_view>

namespace ulie::ops {

std::string_view op_kind_name(OpKind op) noexcept {
    switch (op) {
        case OpKind::kEmbedding:
            return "embedding";
        case OpKind::kRmsNorm:
            return "rms_norm";
        case OpKind::kRope:
            return "rope";
        case OpKind::kSiluMul:
            return "silu_mul";
        case OpKind::kAdd:
            return "add";
        case OpKind::kSoftmax:
            return "softmax";
        case OpKind::kGemm:
            return "gemm";
        case OpKind::kDot:
            return "dot";
        case OpKind::kAxpy:
            return "axpy";
        case OpKind::kArgmax:
            return "argmax";
    }
    return "unknown";
}

}  // namespace ulie::ops
