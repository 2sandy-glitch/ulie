// SPDX-License-Identifier: Apache-2.0
// tokenizer_test_util.h: helpers shared by the tokenizer unit and golden tests: a strict UTF-8
// validator and a tiny byte-level BPE tokenizer.json built in memory (no network, no model).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace ulie::tokenizer::testing {

// True when `s` is well-formed UTF-8 (RFC 3629): no stray continuation bytes, no truncated
// sequences, no overlong forms, no surrogates, nothing above U+10FFFF.
inline bool is_valid_utf8(std::string_view s) {
    std::size_t i = 0;
    while (i < s.size()) {
        const auto b0 = static_cast<unsigned char>(s[i]);
        std::size_t len = 0;
        std::uint32_t cp = 0;
        if (b0 < 0x80U) {
            ++i;
            continue;
        }
        if ((b0 & 0xE0U) == 0xC0U) {
            len = 2;
            cp = b0 & 0x1FU;
        } else if ((b0 & 0xF0U) == 0xE0U) {
            len = 3;
            cp = b0 & 0x0FU;
        } else if ((b0 & 0xF8U) == 0xF0U) {
            len = 4;
            cp = b0 & 0x07U;
        } else {
            return false;
        }
        if (i + len > s.size()) {
            return false;
        }
        for (std::size_t k = 1; k < len; ++k) {
            const auto b = static_cast<unsigned char>(s[i + k]);
            if ((b & 0xC0U) != 0x80U) {
                return false;
            }
            cp = (cp << 6U) | (b & 0x3FU);
        }
        const std::uint32_t min_cp = len == 2 ? 0x80U : (len == 3 ? 0x800U : 0x10000U);
        if (cp < min_cp || cp > 0x10FFFFU || (cp >= 0xD800U && cp <= 0xDFFFU)) {
            return false;
        }
        i += len;
    }
    return true;
}

// UTF-8 encoding of one code point.
inline std::string utf8_of(std::uint32_t cp) {
    std::string out;
    if (cp < 0x80U) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800U) {
        out += static_cast<char>(0xC0U | (cp >> 6U));
        out += static_cast<char>(0x80U | (cp & 0x3FU));
    } else {
        out += static_cast<char>(0xE0U | (cp >> 12U));
        out += static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU));
        out += static_cast<char>(0x80U | (cp & 0x3FU));
    }
    return out;
}

// A GPT-2 style byte-level BPE tokenizer: token id b (0..255) is the single byte b, id 256 is the
// merge "he", id 257 is the special token "<|end|>" (added tokens come after the model vocabulary).
// Every non-ASCII character is split into its bytes, so streaming decode must hold bytes back to
// keep characters whole.
inline std::string byte_level_tokenizer_json() {
    // GPT-2 bytes_to_unicode: printable Latin-1 bytes map to themselves, the rest to U+0100 + n.
    nlohmann::ordered_json vocab = nlohmann::ordered_json::object();
    std::uint32_t shifted = 0;
    for (std::uint32_t b = 0; b < 256; ++b) {
        const bool printable =
            (b >= 0x21U && b <= 0x7EU) || (b >= 0xA1U && b <= 0xACU) || (b >= 0xAEU && b <= 0xFFU);
        const std::uint32_t cp = printable ? b : 0x100U + shifted++;
        vocab[utf8_of(cp)] = b;
    }
    vocab["he"] = 256;
    nlohmann::ordered_json j = {
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"added_tokens", nlohmann::ordered_json::array({{{"id", 257},
                                                         {"content", "<|end|>"},
                                                         {"single_word", false},
                                                         {"lstrip", false},
                                                         {"rstrip", false},
                                                         {"normalized", false},
                                                         {"special", true}}})},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "ByteLevel"},
          {"add_prefix_space", false},
          {"trim_offsets", true},
          {"use_regex", true}}},
        {"post_processor", nullptr},
        {"decoder",
         {{"type", "ByteLevel"},
          {"add_prefix_space", true},
          {"trim_offsets", true},
          {"use_regex", true}}},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", nullptr},
          {"continuing_subword_prefix", nullptr},
          {"end_of_word_suffix", nullptr},
          {"fuse_unk", false},
          {"byte_fallback", false},
          {"ignore_merges", false},
          {"vocab", vocab},
          {"merges", nlohmann::ordered_json::array({"h e"})}}},
    };
    return j.dump();
}

}  // namespace ulie::tokenizer::testing
