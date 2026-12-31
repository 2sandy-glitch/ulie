// SPDX-License-Identifier: Apache-2.0
// write_tiny_gguf.cpp: writes the tiny GGUF model with its text files into a folder, for tests that
// run the ulie program itself.

#include <cstdio>
#include <filesystem>

#include "tiny_gguf_util.h"

int main(int argc, char** argv) {
    if (argc != 2) {
        static_cast<void>(std::fputs("usage: ulie_write_tiny_gguf DIR\n", stderr));
        return 2;
    }
    const std::filesystem::path dir = argv[1];
    const ulie::models::cpu::testing::TinyGguf tiny;
    tiny.write_text_files(dir);
    tiny.write_gguf(dir / "tiny.gguf");
    return 0;
}
