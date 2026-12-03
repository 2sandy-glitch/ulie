// SPDX-License-Identifier: Apache-2.0
// ulie/check.h: ULIE_CHECK(cond, msg), the abort-on-broken-invariant macro.
#pragma once

#include <string_view>

namespace ulie::detail {

// Logs an error line through global_logger() (fields cond, file, line) and aborts.
[[noreturn]] void check_failed(std::string_view cond, std::string_view msg, std::string_view file,
                               int line) noexcept;

}  // namespace ulie::detail

// ULIE_CHECK(cond, msg): for programmer errors only (coding standards section 3). If `cond` is
// false, logs `msg` and aborts, in every build type. User and runtime errors return a Status.
// The if/else shape keeps `if (a) ULIE_CHECK(b, "m"); else ...` binding the else correctly.
// NOLINTBEGIN(cppcoreguidelines-macro-usage)
#define ULIE_CHECK(cond, msg)                 \
    if (static_cast<bool>(cond)) [[likely]] { \
    } else                                    \
        ::ulie::detail::check_failed(#cond, (msg), __FILE__, __LINE__)
// NOLINTEND(cppcoreguidelines-macro-usage)
