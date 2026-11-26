// half_host.h: fp16 / bf16 bit conversions on the CPU, with no CUDA or HIP headers.
// The host side keeps fp16 data as uint16_t bits; the device sees the same bytes as __half.
// Round-to-nearest-even, handles inf/NaN/subnormals. Throwaway spike code.
#pragma once
#include <cstdint>
#include <cstring>

inline float half_bits_to_float(uint16_t h) {
  const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits;
  if (exp == 0) {
    if (man == 0) bits = sign;
    else {  // subnormal: normalise
      exp = 127 - 15 + 1;
      while (!(man & 0x400)) { man <<= 1; --exp; }
      bits = sign | (exp << 23) | ((man & 0x3ff) << 13);
    }
  } else if (exp == 31) bits = sign | 0x7f800000u | (man << 13);
  else bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
  float f; std::memcpy(&f, &bits, 4);
  return f;
}

inline uint16_t float_to_half_bits(float f) {
  uint32_t x; std::memcpy(&x, &f, 4);
  const uint16_t sign = (uint16_t)((x >> 16) & 0x8000);
  const uint32_t ax = x & 0x7fffffffu;
  if (ax >= 0x7f800000u) return sign | 0x7c00 | (ax > 0x7f800000u ? 0x200 : 0);  // inf / NaN
  if (ax >= 0x477ff000u) return sign | 0x7c00;  // rounds to >= 65520 -> inf
  if (ax < 0x38800000u) {                        // below min normal: subnormal or zero
    if (ax < 0x33000000u) return sign;           // < 2^-25 rounds to 0
    const uint32_t e = ax >> 23, m = (ax & 0x7fffff) | 0x800000;
    const int shift = 126 - (int)e;              // 14..24
    uint32_t r = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (r & 1))) ++r;
    return sign | (uint16_t)r;
  }
  uint32_t r = ((ax >> 13) - ((127 - 15) << 10));
  const uint32_t rem = ax & 0x1fff;
  if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) ++r;
  return sign | (uint16_t)r;
}

inline float bf16_bits_to_float(uint16_t b) {
  const uint32_t bits = (uint32_t)b << 16;
  float f; std::memcpy(&f, &bits, 4);
  return f;
}

// Round a float through fp16 (what the GPU sees after a store).
inline float round_f16(float f) { return half_bits_to_float(float_to_half_bits(f)); }
