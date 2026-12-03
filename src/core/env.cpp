// SPDX-License-Identifier: Apache-2.0
// env.cpp: process_env(), the one place that reads the process environment.

#include "ulie/env.h"

#include <cstdlib>
#include <string>
#include <string_view>

#ifdef _WIN32
#define ULIE_ENVIRON _environ  // declared in <cstdlib> by the MSVC runtime
#else
extern "C" {
extern char** environ;  // POSIX; not declared by any standard header
}
#define ULIE_ENVIRON environ
#endif

namespace ulie {

EnvVars process_env() {
    EnvVars vars;
    for (char* const* entry = ULIE_ENVIRON; entry != nullptr && *entry != nullptr; ++entry) {
        const std::string_view text(*entry);
        const size_t eq = text.find('=');
        if (eq == std::string_view::npos || eq == 0) {
            continue;  // Windows keeps entries like "=C:=C:\\" for drive letters
        }
        vars.emplace_back(std::string(text.substr(0, eq)), std::string(text.substr(eq + 1)));
    }
    return vars;
}

}  // namespace ulie

#undef ULIE_ENVIRON
