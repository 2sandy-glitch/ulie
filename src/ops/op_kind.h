// SPDX-License-Identifier: Apache-2.0
// ops/op_kind.h: OpKind, the names of the maths ops the engine runs.
#pragma once

#include <array>
#include <cstdint>
#include <string_view>

namespace ulie::ops {

// One value per maths op. The device layer (T19) adds paged KV and sampler ops later; values are
// only used inside one process, so appending is safe.
enum class OpKind : uint8_t {
    kEmbedding = 0,  // gather rows of the token embedding table
    kRmsNorm = 1,    // y = x / sqrt(mean(x^2) + eps) * w, per row
    kRope = 2,       // rotary position embedding, half-rotation (neox) layout
    kSiluMul = 3,    // SwiGLU: silu(gate) * up
    kAdd = 4,        // residual add
    kSoftmax = 5,    // numerically stable softmax with optional mask and causal length
    kGemm = 6,       // C = alpha * op(A) * op(B) + beta * C
    kDot = 7,        // sum(a[i] * b[i])
    kAxpy = 8,       // y += alpha * x
    kArgmax = 9,     // index of the largest value (greedy pick)
};

inline constexpr std::array<OpKind, 10> kAllOpKinds = {
    OpKind::kEmbedding, OpKind::kRmsNorm, OpKind::kRope, OpKind::kSiluMul, OpKind::kAdd,
    OpKind::kSoftmax,   OpKind::kGemm,    OpKind::kDot,  OpKind::kAxpy,    OpKind::kArgmax,
};

// "embedding", "rms_norm", "rope", "silu_mul", "add", "softmax", "gemm", "dot", "axpy",
// "argmax"; "unknown" for other values.
std::string_view op_kind_name(OpKind op) noexcept;

}  // namespace ulie::ops
