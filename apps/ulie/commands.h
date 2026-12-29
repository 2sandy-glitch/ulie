// SPDX-License-Identifier: Apache-2.0
// commands.h: the ulie sub-commands and the program's exit codes.
#pragma once

#include <span>
#include <string_view>

#include "ulie/status.h"

namespace ulie::app {

// Exit codes of the ulie program (docs/user-guide/running.md section 4).
constexpr int kExitOk = 0;
constexpr int kExitRuntimeError = 1;
constexpr int kExitUsage = 2;           // bad flag, bad setting, bad config file
constexpr int kExitNotImplemented = 3;  // sub-command not built yet (shares the "unsupported" code)
constexpr int kExitUnsupported = 3;     // platform, device or dtype this build cannot run
constexpr int kExitModelLoad = 4;       // model, weights or tokenizer cannot be loaded
constexpr int kExitOutOfMemory = 5;     // the model or its KV cache does not fit at start
constexpr int kExitCheckFailed = 7;     // selftest or bench: a correctness check failed

// The exit code of a start-up step that failed: kExitOutOfMemory when memory ran out, else
// `otherwise`.
int start_exit_code(const Status& status, int otherwise) noexcept;

struct Command {
    std::string_view name;
    std::string_view help;
    std::string_view task;  // task that builds it, for the placeholder message
    bool built = false;     // false: prints the placeholder message and exits kExitNotImplemented
};

// serve, generate, doctor, selftest, bench: all built (generate T11, serve T17, doctor T19,
// selftest T28, bench T29). A command with built = false prints the placeholder message.
std::span<const Command> commands() noexcept;

}  // namespace ulie::app
