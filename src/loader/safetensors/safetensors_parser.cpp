// SPDX-License-Identifier: Apache-2.0
// safetensors_parser.cpp: length prefix, JSON header (via HeaderHandler) and data layout checks.

#include "safetensors/safetensors_parser.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "common/header_handler.h"
#include "ulie/status.h"

namespace ulie::loader::detail {

namespace {

constexpr size_t kLengthBytes = 8;

uint64_t read_le64(std::span<const std::byte> bytes) {
    uint64_t v = 0;
    for (size_t i = 0; i < kLengthBytes; ++i) {
        v |= static_cast<uint64_t>(bytes[i]) << (8 * i);
    }
    return v;
}

std::string quote_name(const std::string& name) {
    constexpr size_t kMax = 160;
    return "'" + (name.size() > kMax ? name.substr(0, kMax) + "..." : name) + "'";
}

// The tensors must tile [0, data_size) exactly: sorted by (begin, end), each begins where the
// previous one ended, and the last ends at data_size. This rejects overlaps, holes and trailing
// bytes (holes are where polyglot files hide data).
Status check_layout(const std::vector<RawTensor>& tensors, uint64_t data_size) {
    for (const RawTensor& t : tensors) {
        if (t.end > data_size) {
            return Status::out_of_range("tensor " + quote_name(t.name) + ": data_offsets end " +
                                        std::to_string(t.end) + " is past the " +
                                        std::to_string(data_size) + "-byte data section");
        }
    }
    std::vector<const RawTensor*> order;
    order.reserve(tensors.size());
    for (const RawTensor& t : tensors) {
        order.push_back(&t);
    }
    std::ranges::sort(order, [](const RawTensor* a, const RawTensor* b) {
        return a->begin != b->begin ? a->begin < b->begin : a->end < b->end;
    });
    uint64_t covered = 0;
    const RawTensor* previous = nullptr;
    for (const RawTensor* t : order) {
        if (t->begin < covered) {
            return Status::parse_error("tensors " + quote_name(previous->name) + " and " +
                                       quote_name(t->name) + " overlap");
        }
        if (t->begin > covered) {
            const std::string gap = std::to_string(t->begin - covered) + " bytes ";
            if (previous == nullptr) {
                return Status::parse_error(gap + "before tensor " + quote_name(t->name) +
                                           " are not covered by any tensor");
            }
            return Status::parse_error(gap + "between tensors " + quote_name(previous->name) +
                                       " and " + quote_name(t->name) +
                                       " are not covered by any tensor");
        }
        covered = t->end;
        previous = t;
    }
    if (covered != data_size) {
        return Status::parse_error(std::to_string(data_size - covered) +
                                   " bytes after the last tensor are not covered by any tensor");
    }
    return {};
}

}  // namespace

Result<SafetensorsHeader> parse_safetensors(std::span<const std::byte> file) {
    if constexpr (std::endian::native != std::endian::little) {
        return Status::unsupported(
            "safetensors data is little-endian and this host is big-endian; ULIE does not support "
            "big-endian hosts");
    }
    if (file.size() < kLengthBytes) {
        return Status::parse_error("file is " + std::to_string(file.size()) +
                                   " bytes, shorter than the 8-byte header length");
    }
    const uint64_t n = read_le64(file);
    if (n == 0) {
        return Status::parse_error("header length is 0; a safetensors header holds at least {}");
    }
    if (n > kMaxHeaderBytes) {
        return Status::out_of_range("header length " + std::to_string(n) +
                                    " exceeds the 100 MB cap");
    }
    const uint64_t available = file.size() - kLengthBytes;
    if (n > available) {
        return Status::out_of_range("header length " + std::to_string(n) +
                                    " is past the end of the file (" + std::to_string(available) +
                                    " bytes after the length)");
    }
    const auto header = file.subspan(kLengthBytes, static_cast<size_t>(n));
    if (header[0] != std::byte{'{'}) {
        return Status::parse_error("header must be a JSON object starting with '{'");
    }

    // nlohmann's lexer treats a NUL byte as the end of input, which would accept "{}\0<junk>".
    // The format has no use for NUL in the header, so refuse it outright.
    if (std::ranges::find(header, std::byte{0}) != header.end()) {
        return Status::parse_error("invalid JSON: header contains a NUL byte");
    }

    HeaderHandler handler;
    const auto* first = reinterpret_cast<const char*>(header.data());
    bool parsed = false;
    try {
        parsed = nlohmann::json::sax_parse(first, first + header.size(), &handler,
                                           nlohmann::json::input_format_t::json,
                                           /*strict=*/true, /*ignore_comments=*/false);
    } catch (const std::exception& e) {  // not expected with a SAX handler; never let it escape
        return Status::parse_error(std::string("invalid JSON: ") + e.what());
    }
    if (!handler.error().ok()) {
        return handler.error();
    }
    if (!parsed) {
        return Status::parse_error("invalid JSON header");
    }

    std::vector<RawTensor>& raw = handler.tensors();
    ULIE_RETURN_IF_ERROR(check_layout(raw, available - n));

    SafetensorsHeader out;
    out.header_bytes = n;
    out.metadata = std::move(handler.metadata());
    out.tensors.reserve(raw.size());
    const uint64_t data_start = kLengthBytes + n;
    for (RawTensor& t : raw) {
        TensorInfo info;
        info.name = std::move(t.name);
        info.dtype = t.dtype;
        info.shape = std::move(t.shape);
        info.offset = data_start + t.begin;  // cannot overflow: end <= file size
        info.nbytes = t.nbytes;
        out.tensors.push_back(std::move(info));
    }
    std::ranges::sort(out.tensors,
                      [](const TensorInfo& a, const TensorInfo& b) { return a.name < b.name; });
    return out;
}

}  // namespace ulie::loader::detail
