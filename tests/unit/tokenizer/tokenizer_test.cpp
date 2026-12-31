// SPDX-License-Identifier: Apache-2.0
// tokenizer_test.cpp: ulie::tokenizer::Tokenizer and StreamingDecoder on a byte-level tokenizer
// built in memory, plus the error paths of the C shim (ulie_tok.h).

#include "ulie/tokenizer.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "loader_test_util.h"
#include "tokenizer_test_util.h"
#include "ulie_tok.h"

namespace {

using ulie::ErrorCode;
using ulie::tokenizer::StreamingDecoder;
using ulie::tokenizer::TokenId;
using ulie::tokenizer::Tokenizer;
using ulie::tokenizer::testing::byte_level_tokenizer_json;
using ulie::tokenizer::testing::is_valid_utf8;

Tokenizer make_tokenizer() {
    auto tok = Tokenizer::from_json(byte_level_tokenizer_json());
    EXPECT_TRUE(tok.ok()) << tok.status().to_string();
    return std::move(tok).value();
}

// Streams `ids` one by one; checks each piece is whole UTF-8 and returns the joined text.
// `held` counts the pushes that returned nothing.
std::string stream_all(const Tokenizer& tok, const std::vector<TokenId>& ids, bool skip_special,
                       int* held = nullptr) {
    StreamingDecoder dec(tok, skip_special);
    std::string joined;
    for (const TokenId id : ids) {
        auto piece = dec.push(id);
        EXPECT_TRUE(piece.ok()) << piece.status().to_string();
        EXPECT_TRUE(is_valid_utf8(*piece)) << "piece after id " << id;
        if (piece->empty() && held != nullptr) {
            ++*held;
        }
        joined += *piece;
    }
    auto tail = dec.finish();
    EXPECT_TRUE(tail.ok()) << tail.status().to_string();
    EXPECT_TRUE(is_valid_utf8(*tail));
    return joined + *tail;
}

TEST(Utf8Validator, AcceptsAndRejects) {
    EXPECT_TRUE(is_valid_utf8("abc"));
    EXPECT_TRUE(is_valid_utf8("தமிழ் 👍🏽 北京"));
    EXPECT_FALSE(is_valid_utf8("\xE0\xAE"));      // truncated Tamil letter
    EXPECT_FALSE(is_valid_utf8("\x80"));          // stray continuation byte
    EXPECT_FALSE(is_valid_utf8("\xC0\xAF"));      // overlong '/'
    EXPECT_FALSE(is_valid_utf8("\xED\xA0\x80"));  // surrogate
}

TEST(Tokenizer, EncodeDecodeRoundTrip) {
    const Tokenizer tok = make_tokenizer();
    EXPECT_EQ(tok.vocab_size(), 258);
    auto ids = tok.encode("hello", false);
    ASSERT_TRUE(ids.ok()) << ids.status().to_string();
    EXPECT_EQ(*ids, (std::vector<TokenId>{256, 'l', 'l', 'o'}));
    auto text = tok.decode(*ids, false);
    ASSERT_TRUE(text.ok());
    EXPECT_EQ(*text, "hello");
}

TEST(Tokenizer, SpecialTokens) {
    const Tokenizer tok = make_tokenizer();
    ASSERT_EQ(tok.special_ids().size(), 1U);
    EXPECT_EQ(tok.special_ids()[0], 257);
    EXPECT_TRUE(tok.is_special(257));
    EXPECT_FALSE(tok.is_special(256));
    EXPECT_EQ(tok.token_to_id("<|end|>"), 257);
    EXPECT_EQ(tok.id_to_token(257), "<|end|>");
    EXPECT_EQ(tok.token_to_id("not-a-token"), std::nullopt);
    EXPECT_EQ(tok.id_to_token(100000), std::nullopt);
    EXPECT_EQ(tok.id_to_token(-1), std::nullopt);

    auto ids = tok.encode("hi<|end|>", false);
    ASSERT_TRUE(ids.ok());
    EXPECT_EQ(*ids, (std::vector<TokenId>{'h', 'i', 257}));
    EXPECT_EQ(tok.decode(*ids, false).value(), "hi<|end|>");
    EXPECT_EQ(tok.decode(*ids, true).value(), "hi");
}

TEST(Tokenizer, DecodeRejectsOutOfRangeIds) {
    const Tokenizer tok = make_tokenizer();
    const std::vector<TokenId> too_big = {'a', 258};
    auto r = tok.decode(too_big, false);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kInvalidArgument);
    EXPECT_NE(r.status().message().find("258"), std::string_view::npos);
    const std::vector<TokenId> negative = {-1};
    EXPECT_EQ(tok.decode(negative, false).status().code(), ErrorCode::kInvalidArgument);
}

TEST(Tokenizer, DecodeOfSplitCharacterUsesReplacementCharacter) {
    const Tokenizer tok = make_tokenizer();
    // "த" is E0 AE A4; only the first two bytes: Hugging Face decode gives U+FFFD.
    const std::vector<TokenId> ids = {0xE0, 0xAE};
    EXPECT_EQ(tok.decode(ids, false).value(), "\xEF\xBF\xBD");
}

TEST(Tokenizer, EncodeRejectsInvalidUtf8) {
    const Tokenizer tok = make_tokenizer();
    auto r = tok.encode(std::string_view("\xE0\xAE", 2), false);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kInvalidArgument);
}

TEST(Tokenizer, OpenErrors) {
    auto missing = Tokenizer::open("/no/such/dir/tokenizer.json");
    ASSERT_FALSE(missing.ok());
    EXPECT_EQ(missing.status().code(), ErrorCode::kNotFound);
    EXPECT_NE(missing.status().message().find("tokenizer.json"), std::string_view::npos);

    auto bad_json = Tokenizer::from_json("{ this is not json");
    ASSERT_FALSE(bad_json.ok());
    EXPECT_EQ(bad_json.status().code(), ErrorCode::kParseError);

    auto wrong_shape = Tokenizer::from_json(R"({"version": "1.0", "model": {"type": "Nope"}})");
    ASSERT_FALSE(wrong_shape.ok());
    EXPECT_EQ(wrong_shape.status().code(), ErrorCode::kParseError);

    auto empty = Tokenizer::from_json("");
    EXPECT_EQ(empty.status().code(), ErrorCode::kParseError);
}

TEST(Tokenizer, HugeFileIsNotRead) {
    const ulie::loader::testing::TempDir temp;
    const std::filesystem::path path = temp.path() / "tokenizer.json";
    std::ofstream(path) << "{}";
    std::error_code ec;
    std::filesystem::resize_file(path, (std::uintmax_t{128} << 20U) + 1, ec);  // sparse
    if (ec) {
        GTEST_SKIP() << "no sparse files here: " << ec.message();
    }
    auto r = Tokenizer::open(path);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kParseError);
    EXPECT_NE(r.status().message().find("larger than 134217728 bytes"), std::string_view::npos)
        << r.status().to_string();
}

TEST(Tokenizer, OpenFromFile) {
    const ulie::loader::testing::TempDir dir;  // per test and per process
    const auto path = dir / "tokenizer.json";
    {
        std::ofstream out(path, std::ios::binary);
        out << byte_level_tokenizer_json();
    }
    auto tok = Tokenizer::open(path);
    ASSERT_TRUE(tok.ok()) << tok.status().to_string();
    EXPECT_EQ(tok->vocab_size(), 258);
}

TEST(Tokenizer, TokenBytesAreTheRealBytesOfOneToken) {
    // ST4: the bytes of the byte-level vocabulary, also where one id is only part of a character.
    const Tokenizer tok = make_tokenizer();
    for (TokenId b = 0; b < 256; ++b) {
        auto bytes = tok.token_bytes(b);
        ASSERT_TRUE(bytes.ok()) << bytes.status().to_string();
        EXPECT_EQ(*bytes, std::string(1, static_cast<char>(static_cast<unsigned char>(b)))) << b;
    }
    EXPECT_EQ(tok.token_bytes(256).value_or(""), "he");
    EXPECT_EQ(tok.token_bytes(257).value_or(""), "<|end|>");  // special tokens show their name
    EXPECT_EQ(tok.token_bytes(258).status().code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(tok.token_bytes(-1).status().code(), ErrorCode::kInvalidArgument);
}

TEST(StreamingDecoder, HoldsBackSplitTamilAndEmoji) {
    const Tokenizer tok = make_tokenizer();
    const std::string text = "தமிழ் 👍🏽 ok ☀️";
    auto ids = tok.encode(text, false);
    ASSERT_TRUE(ids.ok());
    int held = 0;
    EXPECT_EQ(stream_all(tok, *ids, false, &held), text);
    EXPECT_GT(held, 0) << "multi-byte characters must be held back until complete";
}

TEST(StreamingDecoder, FirstPieceComesOnlyWhenCharacterIsComplete) {
    const Tokenizer tok = make_tokenizer();
    StreamingDecoder dec(tok, false);
    // U+0BA4 TAMIL LETTER TA: E0 AE A4.
    EXPECT_EQ(dec.push(0xE0).value(), "");
    EXPECT_EQ(dec.push(0xAE).value(), "");
    EXPECT_EQ(dec.push(0xA4).value(), "த");
    EXPECT_EQ(dec.push('x').value(), "x");
    EXPECT_EQ(dec.finish().value(), "");
}

TEST(StreamingDecoder, FinishFlushesIncompleteBytesAsReplacement) {
    const Tokenizer tok = make_tokenizer();
    const std::vector<TokenId> ids = {'a', 0xF0, 0x9F};
    EXPECT_EQ(stream_all(tok, ids, false), tok.decode(ids, false).value());
    EXPECT_EQ(stream_all(tok, ids, false), "a\xEF\xBF\xBD");
}

TEST(StreamingDecoder, InvalidBytesInTheMiddleMatchFullDecode) {
    const Tokenizer tok = make_tokenizer();
    // A lone continuation byte and a truncated sequence followed by ASCII.
    const std::vector<TokenId> ids = {'a', 0x80, 'b', 0xE0, 0xAE, 'c', 256};
    EXPECT_EQ(stream_all(tok, ids, false), tok.decode(ids, false).value());
}

TEST(StreamingDecoder, SkipsSpecialTokens) {
    const Tokenizer tok = make_tokenizer();
    const std::vector<TokenId> ids = {'h', 'i', 257, '!'};
    EXPECT_EQ(stream_all(tok, ids, true), "hi!");
    EXPECT_EQ(stream_all(tok, ids, false), "hi<|end|>!");
}

TEST(StreamingDecoder, ReleasesAfterTooManyHeldIds) {
    const Tokenizer tok = make_tokenizer();
    // Continuation bytes never complete a character; the decoder must not hold them forever.
    std::vector<TokenId> ids(StreamingDecoder::kMaxHeldIds + 4, 0x80);
    StreamingDecoder dec(tok, false);
    std::string joined;
    bool released_early = false;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        auto piece = dec.push(ids[i]);
        ASSERT_TRUE(piece.ok());
        EXPECT_TRUE(is_valid_utf8(*piece));
        if (!piece->empty() && i + 1 < ids.size()) {
            released_early = true;
        }
        joined += *piece;
    }
    joined += dec.finish().value();
    EXPECT_TRUE(released_early);
    EXPECT_EQ(joined, tok.decode(ids, false).value());
}

TEST(StreamingDecoder, AnIdTheTokenizerLacksAddsNoText) {
    // #178: a padded output layer has rows past the tokenizer's ids, and the sampler may pick one.
    const Tokenizer tok = make_tokenizer();
    const TokenId first = tok.vocab_size();
    for (const TokenId unknown : {first, first + 1, TokenId{9999}}) {
        // Alone, between tokens, and between the bytes of one character (U+0BA4: E0 AE A4).
        EXPECT_EQ(stream_all(tok, {unknown}, true), "");
        EXPECT_EQ(stream_all(tok, {unknown, 'a', unknown, 'b', unknown}, true), "ab");
        EXPECT_EQ(stream_all(tok, {0xE0, unknown, 0xAE, 0xA4}, true), "த");
        EXPECT_EQ(stream_all(tok, {'a', 0xE0, unknown}, true), "a\xEF\xBF\xBD");
    }
}

TEST(StreamingDecoder, RejectsANegativeIdAndStaysUsable) {
    const Tokenizer tok = make_tokenizer();
    StreamingDecoder dec(tok, false);
    EXPECT_EQ(dec.push('a').value(), "a");
    auto bad = dec.push(-1);
    ASSERT_FALSE(bad.ok());
    EXPECT_EQ(bad.status().code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(dec.push('b').value(), "b");
}

// ---- The C shim directly: every pointer is checked, errors carry a message ----------------------

std::string last_error() {
    return ulie_tok_last_error();
}

TEST(TokShimFfi, NullArgumentsAreErrors) {
    UlieTok* tok = nullptr;
    EXPECT_EQ(ulie_tok_create_from_file(nullptr, 5, &tok), ULIE_TOK_ERR_INVALID_ARGUMENT);
    EXPECT_NE(last_error().find("NULL"), std::string::npos);
    EXPECT_EQ(ulie_tok_create_from_bytes(nullptr, 3, &tok), ULIE_TOK_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(ulie_tok_create_from_bytes(reinterpret_cast<const uint8_t*>("{}"), 2, nullptr),
              ULIE_TOK_ERR_INVALID_ARGUMENT);

    UlieTokIds ids{};
    EXPECT_EQ(ulie_tok_encode(nullptr, "a", 1, 0, &ids), ULIE_TOK_ERR_INVALID_ARGUMENT);
    UlieTokString str{};
    EXPECT_EQ(ulie_tok_decode(nullptr, nullptr, 0, 0, &str), ULIE_TOK_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(ulie_tok_vocab_size(nullptr), 0U);
    uint32_t id = 0;
    EXPECT_EQ(ulie_tok_token_to_id(nullptr, "a", 1, &id), ULIE_TOK_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(ulie_tok_special_ids(nullptr, &ids), ULIE_TOK_ERR_INVALID_ARGUMENT);

    // Freeing NULL and zeroed buffers is a no-op.
    ulie_tok_free(nullptr);
    ulie_tok_ids_free(nullptr);
    ulie_tok_string_free(nullptr);
    ulie_tok_ids_free(&ids);
    ulie_tok_string_free(&str);
}

TEST(TokShimFfi, BadPathAndBadJson) {
    UlieTok* tok = nullptr;
    const std::string path = "/no/such/tokenizer.json";
    EXPECT_EQ(ulie_tok_create_from_file(path.data(), path.size(), &tok), ULIE_TOK_ERR_NOT_FOUND);
    EXPECT_EQ(tok, nullptr);
    EXPECT_NE(last_error().find(path), std::string::npos);

    const std::string bad = "[1, 2";
    EXPECT_EQ(
        ulie_tok_create_from_bytes(reinterpret_cast<const uint8_t*>(bad.data()), bad.size(), &tok),
        ULIE_TOK_ERR_PARSE);
    EXPECT_EQ(tok, nullptr);
    EXPECT_FALSE(last_error().empty());

    // A directory is not a file.
    const std::string dir = std::filesystem::temp_directory_path().string();
    EXPECT_EQ(ulie_tok_create_from_file(dir.data(), dir.size(), &tok), ULIE_TOK_ERR_IO);
}

TEST(TokShimFfi, SuccessClearsLastErrorAndBuffersAreOwned) {
    const std::string json = byte_level_tokenizer_json();
    UlieTok* tok = nullptr;
    ASSERT_EQ(ulie_tok_create_from_bytes(reinterpret_cast<const uint8_t*>(json.data()), json.size(),
                                         &tok),
              ULIE_TOK_OK);
    EXPECT_EQ(last_error(), "");
    UlieTokIds ids{};
    ASSERT_EQ(ulie_tok_encode(tok, "hello", 5, 0, &ids), ULIE_TOK_OK);
    EXPECT_EQ(ids.len, 4U);
    UlieTokString text{};
    ASSERT_EQ(ulie_tok_decode(tok, ids.ids, ids.len, 0, &text), ULIE_TOK_OK);
    EXPECT_EQ(std::string(text.data, text.len), "hello");
    EXPECT_EQ(text.data[text.len], '\0');
    uint32_t id = 0;
    EXPECT_EQ(ulie_tok_token_to_id(tok, "zz-missing", 10, &id), ULIE_TOK_ERR_NOT_FOUND);
    ulie_tok_string_free(&text);
    EXPECT_EQ(text.data, nullptr);
    ulie_tok_ids_free(&ids);
    EXPECT_EQ(ids.ids, nullptr);
    ulie_tok_free(tok);
    EXPECT_NE(std::string(ulie_tok_version()).find("tokenizers 0.23"), std::string::npos);
}

}  // namespace
