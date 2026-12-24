// SPDX-License-Identifier: Apache-2.0
// mapped_file.cpp: MappedFile on POSIX (mmap) and Windows (MapViewOfFile), with a read fallback.

#include "common/mapped_file.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>
#include <utility>

#include "ulie/log.h"
#include "ulie/status.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ulie::loader::detail {

namespace {

namespace fs = std::filesystem;

// Maps the whole file read-only. Returns nullptr on failure and sets `why`.
#ifdef _WIN32
void* map_whole_file(const fs::path& path, uint64_t /*size*/, std::string& why) {
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        why = "CreateFileW failed, error " + std::to_string(GetLastError());
        return nullptr;
    }
    HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(file);  // the mapping object keeps its own reference
    if (mapping == nullptr) {
        why = "CreateFileMappingW failed, error " + std::to_string(GetLastError());
        return nullptr;
    }
    void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(mapping);  // the view keeps the mapping alive until UnmapViewOfFile
    if (view == nullptr) {
        why = "MapViewOfFile failed, error " + std::to_string(GetLastError());
    }
    return view;
}

void unmap(void* mapping, size_t /*size*/) noexcept {
    UnmapViewOfFile(mapping);
}
#else
void* map_whole_file(const fs::path& path, uint64_t size, std::string& why) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg): POSIX open is variadic.
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        why = "open failed: " + std::error_code(errno, std::generic_category()).message();
        return nullptr;
    }
    // Non-const pointee: munmap takes void*.
    // NOLINTNEXTLINE(misc-const-correctness)
    void* addr = ::mmap(nullptr, static_cast<size_t>(size), PROT_READ, MAP_PRIVATE, fd, 0);
    const int mmap_errno = errno;  // read before close() can change errno
    ::close(fd);                   // the mapping stays valid after close
    if (addr == MAP_FAILED) {      // NOLINT(cppcoreguidelines-pro-type-cstyle-cast): system macro
        why = "mmap failed: " + std::error_code(mmap_errno, std::generic_category()).message();
        return nullptr;
    }
    return addr;
}

void unmap(void* mapping, size_t size) noexcept {
    ::munmap(mapping, size);
}
#endif

}  // namespace

Result<MappedFile> MappedFile::open(const fs::path& path, MapMode mode) {
    std::error_code ec;
    const fs::file_status st = fs::status(path, ec);
    if (!fs::exists(st)) {
        return Status::not_found(path.string() + ": file not found");
    }
    if (!fs::is_regular_file(st)) {
        return Status::invalid_argument(path.string() + ": not a regular file");
    }
    const uintmax_t size = fs::file_size(path, ec);
    if (ec) {
        return Status::io_error(path.string() + ": cannot get file size: " + ec.message());
    }
    if (size > std::numeric_limits<size_t>::max()) {
        return Status::out_of_range(path.string() + ": file is too large for this address space");
    }

    MappedFile out;
    out.size_ = static_cast<size_t>(size);
    if (out.size_ == 0) {
        return out;
    }
    if (mode == MapMode::kMapOrRead) {
        std::string why;
        out.mapping_ = map_whole_file(path, size, why);
        if (out.mapping_ != nullptr) {
            out.data_ = static_cast<const std::byte*>(out.mapping_);
            return out;
        }
        global_logger().warn("loader", "memory mapping failed; reading the file into memory",
                             {{"file", path.string()}, {"reason", why}});
    }

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return Status::io_error(path.string() + ": cannot open for reading");
    }
    out.buffer_.resize(out.size_);
    in.read(reinterpret_cast<char*>(out.buffer_.data()), static_cast<std::streamsize>(out.size_));
    if (std::cmp_not_equal(in.gcount(), out.size_)) {
        return Status::io_error(path.string() + ": short read (file changed while reading?)");
    }
    out.data_ = out.buffer_.data();
    return out;
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      mapping_(std::exchange(other.mapping_, nullptr)),
      buffer_(std::move(other.buffer_)) {
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        release();
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
        mapping_ = std::exchange(other.mapping_, nullptr);
        buffer_ = std::move(other.buffer_);
    }
    return *this;
}

MappedFile::~MappedFile() {
    release();
}

void MappedFile::drop_pages(size_t offset, size_t n) const noexcept {
    if (mapping_ == nullptr || n == 0 || offset >= size_ || n > size_ - offset) {
        return;
    }
#ifndef _WIN32
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        return;
    }
    // From the start of the first page; pages shared with a neighbour are clean file pages too.
    const auto page = static_cast<size_t>(page_size);
    const size_t first = offset / page * page;
    auto* base = static_cast<std::byte*>(mapping_);
    static_cast<void>(::madvise(base + first, offset + n - first, MADV_DONTNEED));
#endif
}

void MappedFile::release() noexcept {
    if (mapping_ != nullptr) {
        unmap(mapping_, size_);
        mapping_ = nullptr;
    }
    data_ = nullptr;
    size_ = 0;
    buffer_.clear();
}

}  // namespace ulie::loader::detail
