// SPDX-License-Identifier: Apache-2.0
// tokenizer.cpp: ulie::tokenizer::Tokenizer over the Rust shim.

#include "ulie/tokenizer.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

#include "shim_bridge.h"
#include "ulie_tok.h"

namespace ulie::tokenizer {

using detail::OwnedIds;
using detail::OwnedString;
using detail::shim_status;

void Tokenizer::Deleter::operator()(UlieTok* tok) const noexcept {
    ulie_tok_free(tok);
}

Tokenizer::Tokenizer(UlieTok* handle) : handle_(handle) {
}

Result<Tokenizer> Tokenizer::adopt(UlieTok* handle) {
    Tokenizer tok(handle);
    const std::size_t size = ulie_tok_vocab_size(handle);
    if (size == 0 || size > static_cast<std::size_t>(std::numeric_limits<TokenId>::max())) {
        return Status::unsupported("tokenizer vocabulary size " + std::to_string(size) +
                                   " is outside 1..2^31-1");
    }
    tok.vocab_size_ = static_cast<TokenId>(size);
    OwnedIds special;
    ULIE_RETURN_IF_ERROR(
        shim_status(ulie_tok_special_ids(handle, special.out()), "cannot list special tokens"));
    const UlieTokIds& raw = special.get();
    tok.special_ids_.reserve(raw.len);
    for (std::size_t i = 0; i < raw.len; ++i) {
        // Every id is below vocab_size, which fits in TokenId (checked above).
        tok.special_ids_.push_back(static_cast<TokenId>(raw.ids[i]));
    }
    return tok;
}

Result<Tokenizer> Tokenizer::open(const std::filesystem::path& tokenizer_json) {
    const std::u8string u8 = tokenizer_json.u8string();
    const std::string path(u8.begin(), u8.end());
    UlieTok* handle = nullptr;
    ULIE_RETURN_IF_ERROR(shim_status(ulie_tok_create_from_file(path.data(), path.size(), &handle),
                                     "cannot load tokenizer"));
    return adopt(handle);
}

Result<Tokenizer> Tokenizer::from_json(std::string_view json) {
    UlieTok* handle = nullptr;
    ULIE_RETURN_IF_ERROR(
        shim_status(ulie_tok_create_from_bytes(reinterpret_cast<const std::uint8_t*>(json.data()),
                                               json.size(), &handle),
                    "cannot load tokenizer"));
    return adopt(handle);
}

Result<std::vector<TokenId>> Tokenizer::encode(std::string_view text, bool add_special) const {
    OwnedIds ids;
    ULIE_RETURN_IF_ERROR(shim_status(
        ulie_tok_encode(handle_.get(), text.data(), text.size(), add_special ? 1 : 0, ids.out()),
        "encode failed"));
    const UlieTokIds& raw = ids.get();
    std::vector<TokenId> out;
    out.reserve(raw.len);
    for (std::size_t i = 0; i < raw.len; ++i) {
        out.push_back(static_cast<TokenId>(raw.ids[i]));
    }
    return out;
}

std::size_t Tokenizer::min_tokens(std::string_view text) const noexcept {
    std::size_t count = 0;
    const auto status = ulie_tok_min_tokens(handle_.get(), text.data(), text.size(), &count);
    return status == ULIE_TOK_OK ? count : 0;
}

Result<std::string> Tokenizer::decode(std::span<const TokenId> ids, bool skip_special) const {
    std::vector<std::uint32_t> raw;
    raw.reserve(ids.size());
    for (const TokenId id : ids) {
        if (id < 0 || id >= vocab_size_) {
            return Status::invalid_argument("token id " + std::to_string(id) +
                                            " is out of range (vocabulary size " +
                                            std::to_string(vocab_size_) + ")");
        }
        raw.push_back(static_cast<std::uint32_t>(id));
    }
    OwnedString text;
    ULIE_RETURN_IF_ERROR(shim_status(
        ulie_tok_decode(handle_.get(), raw.data(), raw.size(), skip_special ? 1 : 0, text.out()),
        "decode failed"));
    return text.str();
}

std::optional<TokenId> Tokenizer::token_to_id(std::string_view token) const {
    std::uint32_t id = 0;
    if (ulie_tok_token_to_id(handle_.get(), token.data(), token.size(), &id) != ULIE_TOK_OK) {
        return std::nullopt;
    }
    return static_cast<TokenId>(id);
}

std::optional<std::string> Tokenizer::id_to_token(TokenId id) const {
    if (id < 0) {
        return std::nullopt;
    }
    OwnedString token;
    if (ulie_tok_id_to_token(handle_.get(), static_cast<std::uint32_t>(id), token.out()) !=
        ULIE_TOK_OK) {
        return std::nullopt;
    }
    return token.str();
}

bool Tokenizer::is_special(TokenId id) const noexcept {
    return std::ranges::binary_search(special_ids_, id);
}

}  // namespace ulie::tokenizer
