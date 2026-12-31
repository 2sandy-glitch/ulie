// SPDX-License-Identifier: Apache-2.0
// ulie/printable.h: printable(), text from an untrusted file made safe for a log or a terminal.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace ulie {

// Most bytes of one name or value from a file that a message shows.
inline constexpr std::size_t kMaxPrintedBytes = 100;

// At most `max_bytes` of `text`, with "..." after a cut. Printable ASCII stays as it is; a
// backslash becomes "\\" and every other byte "\xNN". So a name in a model file cannot send escape
// codes to a terminal, start a new line, or hide text with Unicode controls.
std::string printable(std::string_view text, std::size_t max_bytes = kMaxPrintedBytes);

}  // namespace ulie
