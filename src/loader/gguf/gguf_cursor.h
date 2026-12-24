// SPDX-License-Identifier: Apache-2.0
// gguf_cursor.h: Cursor, a bounds-checked little-endian reader over GGUF file bytes (T41).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>

#include "ulie/status.h"

namespace ulie::loader::detail {

// Every read fails cleanly (kParseError naming the byte and the field) at the end of the file;
// a string longer than its cap is kOutOfRange before any byte of it is copied.
class Cursor {
public:
    explicit Cursor(std::span<const std::byte> file) : file_(file) {}

    [[nodiscard]] uint64_t pos() const { return pos_; }

    [[nodiscard]] uint64_t left() const { return file_.size() - pos_; }

    template <class T>
    Result<T> read(const char* what) {
        if (left() < sizeof(T)) {
            return truncated(what);
        }
        T v{};
        std::memcpy(&v, file_.data() + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }

    Result<std::string> read_string(const char* what, uint64_t max_bytes) {
        auto len = read<uint64_t>(what);
        if (!len.ok()) {
            return len.status();
        }
        if (*len > max_bytes) {
            return Status::out_of_range(std::string(what) + ": length " + std::to_string(*len) +
                                        " is over the cap of " + std::to_string(max_bytes));
        }
        if (left() < *len) {
            return truncated(what);
        }
        std::string s(reinterpret_cast<const char*>(file_.data() + pos_),  // NOLINT: byte view
                      static_cast<size_t>(*len));
        pos_ += *len;
        return s;
    }

    Status truncated(const char* what) const {
        return Status::parse_error(std::string("truncated at byte ") + std::to_string(pos_) +
                                   " while reading " + what);
    }

private:
    std::span<const std::byte> file_;
    uint64_t pos_ = 0;
};

}  // namespace ulie::loader::detail
