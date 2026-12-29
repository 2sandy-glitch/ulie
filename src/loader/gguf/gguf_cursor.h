// SPDX-License-Identifier: Apache-2.0
// gguf_cursor.h: Cursor, a bounds-checked little-endian reader over GGUF file bytes (T41).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>

#include "ulie/status.h"

namespace ulie::loader::detail {

// Every read fails cleanly at the end of the file (kParseError naming the byte and the field) and
// at the header cap (kOutOfRange): a header that goes on after it is refused there, not after all
// of it was read into memory. A string longer than its own cap is kOutOfRange before any byte of
// it is copied.
class Cursor {
public:
    Cursor(std::span<const std::byte> file, uint64_t cap)
        : file_(file.first(static_cast<size_t>(std::min<uint64_t>(file.size(), cap)))),
          capped_(file.size() > cap) {}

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

    // The error of a read past the last byte the cursor may touch.
    Status truncated(const char* what) const {
        const std::string where = "at byte " + std::to_string(pos_) + " while reading " + what;
        return capped_ ? Status::out_of_range("header goes over the 100 MB cap " + where)
                       : Status::parse_error("truncated " + where);
    }

private:
    std::span<const std::byte> file_;  // cut at the header cap
    bool capped_;                      // the file goes on after the cap
    uint64_t pos_ = 0;
};

}  // namespace ulie::loader::detail
