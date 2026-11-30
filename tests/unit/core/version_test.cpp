// SPDX-License-Identifier: Apache-2.0
// version_test.cpp: ulie::version() must match the ULIE_VERSION_* macros. No framework until T02.

#include "ulie/version.h"

#include <iostream>
#include <string>
#include <string_view>

int main() {
    const std::string expected = std::to_string(ULIE_VERSION_MAJOR) + "." +
                                 std::to_string(ULIE_VERSION_MINOR) + "." +
                                 std::to_string(ULIE_VERSION_PATCH);
    const std::string_view actual = ulie::version();
    if (actual != expected || actual != std::string_view(ULIE_VERSION_STRING)) {
        std::cerr << "version mismatch: ulie::version()='" << actual << "', macros='" << expected
                  << "', ULIE_VERSION_STRING='" << ULIE_VERSION_STRING << "'\n";
        return 1;
    }
    std::cout << "ulie::version() = " << actual << '\n';
    return 0;
}
