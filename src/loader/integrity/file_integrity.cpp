// SPDX-License-Identifier: Apache-2.0
// file_integrity.cpp: sha256_file and verify_file (ADR-0020 decision 7, NFR-S10).

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>

#include "common/mapped_file.h"
#include "integrity/sha256.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace ulie::loader {

namespace {

bool is_lower_hex_digit(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

// Lower-cases `hex` if it is exactly 64 hex digits; empty otherwise.
std::string normalised_digest(std::string_view hex) {
    constexpr size_t kDigits = 64;
    if (hex.size() != kDigits) {
        return {};
    }
    std::string out(hex);
    for (char& c : out) {
        if (c >= 'A' && c <= 'F') {
            c = static_cast<char>(c - 'A' + 'a');
        } else if (!is_lower_hex_digit(c)) {
            return {};
        }
    }
    return out;
}

}  // namespace

Result<std::string> sha256_file(const std::filesystem::path& path) {
    ULIE_ASSIGN_OR_RETURN(const detail::MappedFile file,
                          detail::MappedFile::open(path, MapMode::kMapOrRead));
    detail::Sha256 sha;
    // Hash in slices so a 1+ GB mapping is paged in sequentially, a slice at a time.
    constexpr size_t kSlice = size_t{16} << 20;
    const auto bytes = file.bytes();
    for (size_t at = 0; at < bytes.size(); at += kSlice) {
        sha.update(bytes.subspan(at, std::min(kSlice, bytes.size() - at)));
    }
    return detail::Sha256::to_hex(sha.finish());
}

Status verify_file(const std::filesystem::path& path, std::string_view expected_hex) {
    const std::string expected = normalised_digest(expected_hex);
    if (expected.empty()) {
        return Status::invalid_argument("expected SHA-256 for " + path.string() +
                                        " must be 64 hex digits, got \"" +
                                        std::string(expected_hex.substr(0, 80)) + "\"");
    }
    ULIE_ASSIGN_OR_RETURN(const std::string actual, sha256_file(path));
    if (actual != expected) {
        return Status::invalid_argument("SHA-256 mismatch for " + path.string() + ": expected " +
                                        expected + ", got " + actual +
                                        ". The file is corrupt or not the pinned revision; "
                                        "download it again.");
    }
    return {};
}

}  // namespace ulie::loader
