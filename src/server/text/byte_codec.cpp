// SPDX-License-Identifier: Apache-2.0
// byte_codec.cpp: one id per byte, for the fake engine (tests and --fake-engine only).

#include "server/text/byte_codec.h"

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "server/text/text_codec.h"
#include "ulie/status.h"

namespace ulie::server {

namespace {

std::vector<TokenId> bytes_to_ids(std::string_view text) {
    std::vector<TokenId> ids;
    ids.reserve(text.size());
    for (const char c : text) {
        ids.push_back(static_cast<TokenId>(static_cast<unsigned char>(c)));
    }
    return ids;
}

// Bytes a UTF-8 sequence starting with `lead` has; 1 for a byte that cannot start one.
std::size_t sequence_length(unsigned char lead) noexcept {
    if (lead >= 0xF0 && lead <= 0xF4) {
        return 4;
    }
    if (lead >= 0xE0 && lead <= 0xEF) {
        return 3;
    }
    if (lead >= 0xC2 && lead <= 0xDF) {
        return 2;
    }
    return 1;
}

class ByteDecoder final : public TokenDecoder {
public:
    Result<std::string> push(TokenId id) override {
        if (id < 0 || id > 255) {
            return Status::out_of_range("byte token id " + std::to_string(id) + " is over 255");
        }
        held_.push_back(static_cast<char>(static_cast<unsigned char>(id)));
        const std::size_t n = complete_utf8_prefix(held_);
        std::string out = held_.substr(0, n);
        held_.erase(0, n);
        return out;
    }

    Result<std::string> finish() override {
        std::string out;
        if (!held_.empty()) {
            out = "\xEF\xBF\xBD";  // U+FFFD for the incomplete character, as decode() does
        }
        held_.clear();
        return out;
    }

private:
    std::string held_;
};

}  // namespace

std::size_t complete_utf8_prefix(std::string_view bytes) noexcept {
    std::size_t i = 0;
    while (i < bytes.size()) {
        const std::size_t len = sequence_length(static_cast<unsigned char>(bytes[i]));
        if (i + len > bytes.size()) {
            // Incomplete at the end, unless a byte inside is not a continuation byte.
            for (std::size_t j = i + 1; j < bytes.size(); ++j) {
                if ((static_cast<unsigned char>(bytes[j]) & 0xC0U) != 0x80U) {
                    return bytes.size();  // broken: release everything
                }
            }
            return i;
        }
        i += len;
    }
    return bytes.size();
}

Result<std::vector<TokenId>> ByteCodec::encode_prompt(std::string_view text) const {
    return bytes_to_ids(text);
}

Result<std::vector<TokenId>> ByteCodec::encode_chat(const std::vector<ChatTurn>& messages,
                                                    const ChatEncodeOptions& /*options*/) const {
    std::string text;
    for (const ChatTurn& m : messages) {
        text += "<|" + m.role + "|>\n" + m.content + "\n";
    }
    text += "<|assistant|>\n";
    return bytes_to_ids(text);
}

Result<std::string> ByteCodec::token_bytes(TokenId id) const {
    if (id < 0 || id > 255) {
        return Status::invalid_argument("byte token id " + std::to_string(id) + " is over 255");
    }
    return std::string(1, static_cast<char>(static_cast<unsigned char>(id)));
}

std::unique_ptr<TokenDecoder> ByteCodec::make_decoder() const {
    return std::make_unique<ByteDecoder>();
}

}  // namespace ulie::server
