// SPDX-License-Identifier: Apache-2.0
// pickle_guard.h: refuses pickle checkpoints by file name and by magic bytes, without running them.
#pragma once

#include <cstddef>
#include <filesystem>
#include <span>

#include "ulie/status.h"

namespace ulie::loader::detail {

// True for names PyTorch and friends use for pickle checkpoints: .bin, .pt, .pth, .ckpt, .pkl
// (ASCII case ignored).
bool has_pickle_extension(const std::filesystem::path& path);

// True when `head` (the first bytes of a file) starts like a pickle: protocol 2-5 (0x80 0x02..0x05)
// or a zip archive ("PK\x03\x04", PyTorch's torch.save format since 1.6, which wraps a pickle).
// A safetensors file whose 8-byte length happens to start with 0x80 0x02 has '{' at byte 8, and
// is not reported.
bool has_pickle_magic(std::span<const std::byte> head);

// kUnsupported: "<path> is a pickle checkpoint ... convert it to safetensors".
Status pickle_refusal(const std::filesystem::path& path);

}  // namespace ulie::loader::detail
