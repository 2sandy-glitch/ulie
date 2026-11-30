// SPDX-License-Identifier: Apache-2.0
// checked_math.h: overflow-checked integer add and multiply (module-private to src/core).
#pragma once

#include <concepts>
#include <limits>
#include <optional>

// std::ckd_add / std::ckd_mul arrive in C++26. Until then GCC and Clang use their overflow
// builtins (one instruction plus a flag test) and other compilers (MSVC) use the portable code in
// detail::, which the unit tests check against the builtins for the same inputs.
#if defined(__GNUC__) || defined(__clang__)
#define ULIE_HAVE_OVERFLOW_BUILTINS 1  // NOLINT(cppcoreguidelines-macro-usage)
#else
#define ULIE_HAVE_OVERFLOW_BUILTINS 0  // NOLINT(cppcoreguidelines-macro-usage)
#endif

namespace ulie::core {

// Plain integers only: bool and character types make no sense here.
template <class T>
concept CheckedInteger = std::integral<T> && !std::same_as<T, bool>;

namespace detail {

template <CheckedInteger T>
constexpr std::optional<T> portable_checked_add(T a, T b) noexcept {
    if constexpr (std::numeric_limits<T>::is_signed) {
        if ((b > 0 && a > std::numeric_limits<T>::max() - b) ||
            (b < 0 && a < std::numeric_limits<T>::min() - b)) {
            return std::nullopt;
        }
    } else {
        if (a > std::numeric_limits<T>::max() - b) {
            return std::nullopt;
        }
    }
    return static_cast<T>(a + b);
}

template <CheckedInteger T>
constexpr std::optional<T> portable_checked_mul(T a, T b) noexcept {
    if (a == 0 || b == 0) {
        return T{0};
    }
    constexpr T kMax = std::numeric_limits<T>::max();
    if constexpr (std::numeric_limits<T>::is_signed) {
        constexpr T kMin = std::numeric_limits<T>::min();
        // Four sign cases; each compares against a quotient. No quotient overflows: neither a
        // nor b is 0 here, and kMin / -1 never happens (the divisor in each case has the other
        // sign).
        if (a > 0) {
            if (b > 0 ? a > kMax / b : b < kMin / a) {
                return std::nullopt;
            }
        } else {
            if (b > 0 ? a < kMin / b : b < kMax / a) {
                return std::nullopt;
            }
        }
    } else {
        if (a > kMax / b) {
            return std::nullopt;
        }
    }
    return static_cast<T>(a * b);
}

}  // namespace detail

// a + b, or nullopt when the exact sum does not fit in T.
template <CheckedInteger T>
[[nodiscard]] constexpr std::optional<T> checked_add(T a, T b) noexcept {
#if ULIE_HAVE_OVERFLOW_BUILTINS
    T out{};
    if (__builtin_add_overflow(a, b, &out)) {
        return std::nullopt;
    }
    return out;
#else
    return detail::portable_checked_add(a, b);
#endif
}

// a * b, or nullopt when the exact product does not fit in T.
template <CheckedInteger T>
[[nodiscard]] constexpr std::optional<T> checked_mul(T a, T b) noexcept {
#if ULIE_HAVE_OVERFLOW_BUILTINS
    T out{};
    if (__builtin_mul_overflow(a, b, &out)) {
        return std::nullopt;
    }
    return out;
#else
    return detail::portable_checked_mul(a, b);
#endif
}

}  // namespace ulie::core
