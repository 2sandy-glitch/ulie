// SPDX-License-Identifier: Apache-2.0
// printable.cpp: printable().

#include "ulie/printable.h"

#include <cstddef>
#include <string>
#include <string_view>

namespace ulie {

std::string printable(std::string_view text, std::size_t max_bytes) {
    constexpr std::string_view kHex = "0123456789abcdef";
    std::string out;
    for (const char c : text.substr(0, max_bytes)) {
        const auto byte = static_cast<unsigned char>(c);
        if (c == '\\') {
            out += "\\\\";
        } else if (byte >= 0x20U && byte <= 0x7EU) {
            out += c;
        } else {
            out += "\\x";
            out += kHex[byte >> 4U];
            out += kHex[byte & 0xFU];
        }
    }
    if (text.size() > max_bytes) {
        out += "...";
    }
    return out;
}

}  // namespace ulie
