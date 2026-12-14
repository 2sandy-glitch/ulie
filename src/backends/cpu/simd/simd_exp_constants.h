// SPDX-License-Identifier: Apache-2.0
// backends/cpu/simd/simd_exp_constants.h: constants of the vector exp (Cephes expf method, as in
// avx_mathfun by J. Pommier, zlib licence). Shared by the AVX2, AVX-512 and NEON versions. Private.
#pragma once

namespace ulie::cpu::detail {

// Range: above kExpHi the input is clamped; below kExpLo (ln FLT_MIN) the result is 0.
inline constexpr float kExpHi = 88.0F;
inline constexpr float kExpLo = -87.3365447505F;
// ln 2 split in two (Cody-Waite) so n * kLn2Hi is exact: kLn2Hi + kLn2Lo = ln 2. These are not
// std::numbers::ln2 on purpose.
inline constexpr float kLn2Hi = 0.693359375F;     // NOLINT(modernize-use-std-numbers)
inline constexpr float kLn2Lo = -2.12194440e-4F;  // NOLINT(modernize-use-std-numbers)
// exp(r) - 1 - r ~= r^2 * (p0 r^5 + p1 r^4 + ... + p5) on [-ln2/2, ln2/2].
inline constexpr float kExpP0 = 1.9875691500E-4F;
inline constexpr float kExpP1 = 1.3981999507E-3F;
inline constexpr float kExpP2 = 8.3334519073E-3F;
inline constexpr float kExpP3 = 4.1665795894E-2F;
inline constexpr float kExpP4 = 1.6666665459E-1F;
inline constexpr float kExpP5 = 5.0000001201E-1F;

}  // namespace ulie::cpu::detail
