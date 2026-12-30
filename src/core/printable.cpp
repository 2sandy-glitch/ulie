// SPDX-License-Identifier: Apache-2.0
// printable.cpp: printable().

#include "ulie/printable.h"

#include <cstddef>
#include <string>
#include <string_view>

namespace ulie {

std::string printable(std::string_view text, std::size_t /*max_bytes*/) {
    return std::string(text);
}

}  // namespace ulie
