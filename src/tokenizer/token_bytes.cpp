// SPDX-License-Identifier: Apache-2.0
// token_bytes.cpp: the raw bytes of one vocabulary entry, for log-probabilities (ST4).
//
// decode() of a single id is right except in two cases: a token holding part of a character
// decodes to U+FFFD, and a sentence-piece decoder drops the first token's leading space. Both are
// read back from the vocabulary spelling instead.

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "ulie/tokenizer.h"

namespace ulie::tokenizer {

namespace {

constexpr std::string_view kReplacement = "\xEF\xBF\xBD";  // U+FFFD
constexpr std::string_view kMetaspace = "\xE2\x96\x81";    // U+2581, a space in sentence-piece

// The byte-level alphabet (GPT-2 bytes_to_unicode): printable Latin-1 bytes are their own code
// point, the other 68 bytes are U+0100, U+0101, ... in order. Index: code point; -1: not used.
constexpr std::size_t kAlphabetEnd = 0x100 + 68;

constexpr std::array<int16_t, kAlphabetEnd> byte_of_code_point() {
    std::array<int16_t, kAlphabetEnd> out{};
    out.fill(-1);
    std::size_t shifted = 0x100;
    for (std::size_t b = 0; b < 256; ++b) {
        const bool printable =
            (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        out[printable ? b : shifted++] = static_cast<int16_t>(b);
    }
    return out;
}

// The bytes of a byte-level spelling, or nullopt when a character is outside the alphabet.
std::optional<std::string> from_byte_level(std::string_view piece) {
    static constexpr std::array<int16_t, kAlphabetEnd> kByteOf = byte_of_code_point();
    std::string out;
    for (std::size_t i = 0; i < piece.size(); ++i) {
        std::size_t cp = static_cast<unsigned char>(piece[i]);
        if (cp >= 0x80) {  // the alphabet needs at most two UTF-8 bytes per character
            if ((cp & 0xE0U) != 0xC0U || i + 1 >= piece.size()) {
                return std::nullopt;
            }
            ++i;
            cp = ((cp & 0x1FU) << 6U) | (static_cast<unsigned char>(piece[i]) & 0x3FU);
        }
        if (cp >= kAlphabetEnd || kByteOf[cp] < 0) {
            return std::nullopt;
        }
        out.push_back(static_cast<char>(static_cast<unsigned char>(kByteOf[cp])));
    }
    return out;
}

// The byte of a byte-fallback token "<0xE0>", or nullopt.
std::optional<std::string> from_byte_fallback(std::string_view piece) {
    if (piece.size() != 6 || !piece.starts_with("<0x") || piece.back() != '>') {
        return std::nullopt;
    }
    unsigned value = 0;
    const char* first = piece.data() + 3;
    const auto [end, error] = std::from_chars(first, first + 2, value, 16);
    if (error != std::errc{} || end != first + 2) {
        return std::nullopt;
    }
    return std::string(1, static_cast<char>(static_cast<unsigned char>(value)));
}

}  // namespace

Result<std::string> Tokenizer::token_bytes(TokenId id) const {
    ULIE_ASSIGN_OR_RETURN(std::string text,
                          decode(std::span<const TokenId>(&id, 1), /*skip_special=*/false));
    const std::string piece = id_to_token(id).value_or(std::string());
    if (text.find(kReplacement) != std::string::npos) {
        if (std::optional<std::string> byte = from_byte_fallback(piece)) {
            return *std::move(byte);
        }
        if (std::optional<std::string> bytes = from_byte_level(piece)) {
            return *std::move(bytes);
        }
    }
    if (piece.starts_with(kMetaspace) && !text.starts_with(' ')) {
        text.insert(text.begin(), ' ');
    }
    return text;
}

}  // namespace ulie::tokenizer
