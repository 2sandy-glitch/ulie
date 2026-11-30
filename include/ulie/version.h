// SPDX-License-Identifier: Apache-2.0
// ulie/version.h: ULIE version macros (generated from CMake project()) and ulie::version().
#pragma once

#include <string_view>

#include "ulie/version_config.h"  // ULIE_VERSION_MAJOR/MINOR/PATCH, ULIE_VERSION_STRING

namespace ulie {

// The version as "MAJOR.MINOR.PATCH", for example "0.1.0".
std::string_view version() noexcept;

}  // namespace ulie
