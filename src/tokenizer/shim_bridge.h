// SPDX-License-Identifier: Apache-2.0
// shim_bridge.h: private glue between the C shim (ulie_tok.h) and ULIE types: status mapping and
// RAII owners for the buffers the shim hands out.
#pragma once

#include <string>
#include <string_view>

#include "ulie/status.h"
#include "ulie_tok.h"

namespace ulie::tokenizer::detail {

// A shim status as a ULIE Status, with the shim's last error message after `context`.
Status shim_status(ulie_tok_status code, std::string_view context);

// Owns a UlieTokIds until it goes out of scope.
class OwnedIds {
public:
    OwnedIds() = default;
    OwnedIds(const OwnedIds&) = delete;
    OwnedIds& operator=(const OwnedIds&) = delete;
    OwnedIds(OwnedIds&&) = delete;
    OwnedIds& operator=(OwnedIds&&) = delete;

    ~OwnedIds() { ulie_tok_ids_free(&raw_); }

    UlieTokIds* out() noexcept { return &raw_; }

    [[nodiscard]] const UlieTokIds& get() const noexcept { return raw_; }

private:
    UlieTokIds raw_{};
};

// Owns a UlieTokString until it goes out of scope.
class OwnedString {
public:
    OwnedString() = default;
    OwnedString(const OwnedString&) = delete;
    OwnedString& operator=(const OwnedString&) = delete;
    OwnedString(OwnedString&&) = delete;
    OwnedString& operator=(OwnedString&&) = delete;

    ~OwnedString() { ulie_tok_string_free(&raw_); }

    UlieTokString* out() noexcept { return &raw_; }

    [[nodiscard]] std::string str() const {
        return raw_.data != nullptr ? std::string(raw_.data, raw_.len) : std::string();
    }

private:
    UlieTokString raw_{};
};

}  // namespace ulie::tokenizer::detail
