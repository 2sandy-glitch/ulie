// SPDX-License-Identifier: Apache-2.0
// loader_test_util.h: builds safetensors bytes in memory and writes them to per-test temp folders.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#if defined(_WIN32)
#include <process.h>
#define ULIE_TEST_GETPID _getpid  // NOLINT(cppcoreguidelines-macro-usage)
#else
#include <unistd.h>
#define ULIE_TEST_GETPID getpid  // NOLINT(cppcoreguidelines-macro-usage)
#endif

namespace ulie::loader::testing {

using Bytes = std::vector<std::byte>;

// A folder that exists for the life of the object. The name holds the test name, the process id
// and a counter, because ctest runs every TEST() as its own process, in parallel.
class TempDir {
public:
    TempDir() {
        static std::atomic<int> counter{0};
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        std::string name = "ulie_loader_";
        if (info != nullptr) {
            name += std::string(info->test_suite_name()) + "_" + info->name() + "_";
        }
        name += std::to_string(ULIE_TEST_GETPID()) + "_" + std::to_string(counter++);
        path_ = std::filesystem::path(::testing::TempDir()) / name;
        std::filesystem::remove_all(path_);
        std::filesystem::create_directories(path_);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    TempDir(TempDir&&) = delete;
    TempDir& operator=(TempDir&&) = delete;

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }

    [[nodiscard]] const std::filesystem::path& path() const { return path_; }

    [[nodiscard]] std::filesystem::path operator/(std::string_view name) const {
        return path_ / name;
    }

private:
    std::filesystem::path path_;
};

inline Bytes to_bytes(std::string_view text) {
    Bytes out(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        out[i] = static_cast<std::byte>(text[i]);
    }
    return out;
}

// 8-byte little-endian length `header_len`, then `header`, then `data`. The length is given
// separately so tests can lie about it.
inline Bytes raw_file(uint64_t header_len, std::string_view header, const Bytes& data = {}) {
    Bytes out;
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<std::byte>((header_len >> (8 * i)) & 0xFFU));
    }
    const Bytes h = to_bytes(header);
    out.insert(out.end(), h.begin(), h.end());
    out.insert(out.end(), data.begin(), data.end());
    return out;
}

// A file whose length field is honest.
inline Bytes st_file(std::string_view header, const Bytes& data = {}) {
    return raw_file(header.size(), header, data);
}

// `n` bytes 0, 1, 2, ... (mod 256), so views can be checked byte by byte.
inline Bytes pattern(size_t n, uint8_t start = 0) {
    Bytes out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<std::byte>(static_cast<uint8_t>(start + i));
    }
    return out;
}

struct TestTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    size_t nbytes;
};

// A valid file: tensors laid out back to back in the given order, header padded to 8 bytes with
// spaces (as the reference writer does). Data bytes are a pattern starting at `seed`.
inline Bytes valid_file(const std::vector<TestTensor>& tensors, std::string_view metadata = "",
                        uint8_t seed = 0) {
    std::string header = "{";
    if (!metadata.empty()) {
        header += "\"__metadata__\":" + std::string(metadata);
    }
    size_t offset = 0;
    for (const TestTensor& t : tensors) {
        if (header.size() > 1) {
            header += ",";
        }
        header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            header += (i != 0 ? "," : "") + std::to_string(t.shape[i]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + t.nbytes) + "]}";
        offset += t.nbytes;
    }
    header += "}";
    while (header.size() % 8 != 0) {
        header += ' ';
    }
    return st_file(header, pattern(offset, seed));
}

inline void write_file(const std::filesystem::path& path, std::span<const std::byte> bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    ASSERT_TRUE(out.good()) << "cannot write " << path;
}

inline void write_text(const std::filesystem::path& path, std::string_view text) {
    write_file(path, to_bytes(text));
}

}  // namespace ulie::loader::testing
