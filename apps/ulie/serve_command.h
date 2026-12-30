// SPDX-License-Identifier: Apache-2.0
// serve_command.h: `ulie serve`, the OpenAI-compatible HTTP server (T17).
#pragma once

#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <string>

#include "ulie/config.h"

namespace ulie::app {

// The sub-command's own flags. Both are hidden from --help: development and tests only.
struct ServeArgs {
    // Serve a deterministic fake engine with a byte tokenizer instead of a model (no --model
    // needed). FOR TESTS ONLY: the replies are not model output.
    bool fake_engine = false;
    int64_t fake_token_delay_ms = 0;
};

// Loads the model (or the fake engine), binds config.host:config.port (port 0 picks a free one),
// prints "ulie serve: listening on http://HOST:PORT" to `out`, and serves until SIGINT or
// SIGTERM, then drains (drain-timeout-s) and returns 0. Exit codes as `ulie generate`, plus
// kExitRuntimeError when the address cannot be bound.
int run_serve(const Config& config, const ServeArgs& args, std::ostream& out, std::ostream& err);

// The served model name for a folder or GGUF file: "org/name" inside a Hugging Face cache snapshot
// (.../models--org--name/snapshots/<sha>), else its own name.
std::string default_served_name(const std::filesystem::path& model);

}  // namespace ulie::app
