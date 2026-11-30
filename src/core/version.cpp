// SPDX-License-Identifier: Apache-2.0
// version.cpp: the run-time view of the version numbers set by project() in CMakeLists.txt.

#include "ulie/version.h"

namespace ulie {

std::string_view version() noexcept {
    return ULIE_VERSION_STRING;
}

}  // namespace ulie
