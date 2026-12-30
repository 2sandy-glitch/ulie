// SPDX-License-Identifier: Apache-2.0
// mapped_file.h: MappedFile, a read-only file in memory (mmap / MapViewOfFile, or a read copy).
#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

#include "ulie/loader.h"
#include "ulie/status.h"

namespace ulie::loader::detail {

// The whole contents of one file, read-only, for the life of the object. Move-only.
// POSIX uses mmap(PROT_READ, MAP_PRIVATE); Windows uses CreateFileMapping + MapViewOfFile. If
// mapping fails (or MapMode::kRead asks), the file is read into an owned buffer instead; with
// kMapOrRead that fallback is logged at warn (D23: fall back and log).
// An empty file gives an empty span and maps nothing.
class MappedFile {
public:
    // Errors: kNotFound (no such file), kInvalidArgument (not a regular file), kIoError.
    static Result<MappedFile> open(const std::filesystem::path& path, MapMode mode);

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;
    ~MappedFile();

    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return {data_, size_}; }

    // Hint (RFC-0006): bytes [offset, offset + n) are not needed in memory now. Mapped pages leave
    // the resident set (madvise MADV_DONTNEED; the mapping is read-only, so nothing is lost and a
    // later read maps them again). Does nothing for the read fallback, out-of-range input and on
    // Windows.
    void drop_pages(size_t offset, size_t n) const noexcept;

    // True when the bytes come from a mapping, false for the read fallback (and empty files).
    [[nodiscard]] bool is_mapped() const noexcept { return mapping_ != nullptr; }

private:
    MappedFile() = default;
    void release() noexcept;

    const std::byte* data_ = nullptr;
    size_t size_ = 0;
    void* mapping_ = nullptr;        // start of the OS mapping; nullptr when not mapped
    std::vector<std::byte> buffer_;  // read fallback
};

}  // namespace ulie::loader::detail
