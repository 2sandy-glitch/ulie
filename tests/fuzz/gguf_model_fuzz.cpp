// SPDX-License-Identifier: Apache-2.0
// gguf_model_fuzz.cpp: libFuzzer target for what follows the GGUF parser (RFC-0009): the config
// from the metadata, the token list, the stop ids, the weights and one step of the model.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <span>
#include <string>
#include <system_error>

#include <unistd.h>

#include "gguf_recipe.h"

namespace {

// The model file must have a path. The folder goes away at a normal end; after a crash it stays,
// with the file that caused it.
struct WorkDir {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
                                 ("ulie_gguf_model_fuzz_" + std::to_string(getpid()));

    WorkDir() { std::filesystem::create_directories(path); }

    WorkDir(const WorkDir&) = delete;
    WorkDir& operator=(const WorkDir&) = delete;
    WorkDir(WorkDir&&) = delete;
    WorkDir& operator=(WorkDir&&) = delete;

    ~WorkDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

}  // namespace

// The input is a recipe of changes to a valid file (gguf_recipe.h). A broken rule traps; ASan and
// UBSan turn memory and arithmetic bugs into a crash.
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    static const WorkDir dir;
    const auto result = ulie::models::cpu::testing::run_recipe(std::span(data, size), dir.path);
    if (!result.broken.empty()) {
        std::fprintf(stderr, "broken rule: %s; the file is in %s\n", result.broken.c_str(),
                     dir.path.string().c_str());
        __builtin_trap();
    }
    return 0;
}
