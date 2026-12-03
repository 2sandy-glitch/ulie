// SPDX-License-Identifier: Apache-2.0
// ulie/env.h: EnvVars, a copy of environment variables, and process_env() to read them once.
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace ulie {

// Name/value pairs. Config code takes this instead of calling getenv(), so tests pass their own
// environment and never touch the real process environment.
using EnvVars = std::vector<std::pair<std::string, std::string>>;

// A snapshot of the current process environment. Call once at start-up, before other threads.
EnvVars process_env();

}  // namespace ulie
