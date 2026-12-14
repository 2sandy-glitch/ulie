// SPDX-License-Identifier: Apache-2.0
// pickle_guard.cpp: pickle checkpoint detection by extension and magic bytes (ADR-0010).

#include "integrity/pickle_guard.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

#include "ulie/status.h"

namespace ulie::loader::detail {

bool has_pickle_extension(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    for (char& c : ext) {
        c = static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    }
    constexpr std::array<std::string_view, 5> kPickleExtensions = {".bin", ".pt", ".pth", ".ckpt",
                                                                   ".pkl"};
    return std::ranges::any_of(kPickleExtensions, [&ext](std::string_view e) { return ext == e; });
}

bool has_pickle_magic(std::span<const std::byte> head) {
    constexpr size_t kJsonStart = 8;  // where a safetensors header begins
    if (head.size() > kJsonStart && head[kJsonStart] == std::byte{'{'}) {
        return false;
    }
    if (head.size() >= 2 && head[0] == std::byte{0x80} && head[1] >= std::byte{0x02} &&
        head[1] <= std::byte{0x05}) {
        return true;
    }
    return head.size() >= 4 && head[0] == std::byte{'P'} && head[1] == std::byte{'K'} &&
           head[2] == std::byte{0x03} && head[3] == std::byte{0x04};
}

Status pickle_refusal(const std::filesystem::path& path) {
    return Status::unsupported(
        path.string() +
        " is a pickle checkpoint (PyTorch .bin/.pt/.pth/.ckpt). Pickle files can run code when "
        "loaded, so ULIE never opens them. Use the model's .safetensors files, or convert it to "
        "safetensors offline (for example with the safetensors Python package).");
}

}  // namespace ulie::loader::detail
