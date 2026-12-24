// SPDX-License-Identifier: Apache-2.0
// gguf_parser_rust.cpp: parse_gguf_rust, the safe-Rust GGUF header parser (src/loader/gguf/rust,
// RFC-0004, D41) called through the Rust shim's C ABI (ulie_gguf.h). It returns the same
// GgufHeader, error classes and messages as parse_gguf_cpp.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gguf/gguf_parser.h"
#include "ulie/gguf.h"
#include "ulie/status.h"
#include "ulie_gguf.h"

namespace ulie::loader::detail {

namespace {

struct HeaderFree {
    void operator()(UlieGgufHeader* h) const noexcept { ulie_gguf_header_free(h); }
};

Status from_shim(ulie_tok_status s) {
    std::string message = ulie_tok_last_error();
    switch (s) {
        case ULIE_TOK_ERR_PARSE:
            return Status::parse_error(std::move(message));
        case ULIE_TOK_ERR_OUT_OF_RANGE:
            return Status::out_of_range(std::move(message));
        case ULIE_TOK_ERR_UNSUPPORTED:
            return Status::unsupported(std::move(message));
        default:
            return Status::internal("GGUF parser (Rust) failed with status " + std::to_string(s) +
                                    ": " + message);
    }
}

std::string text(const char* data, size_t len) {
    return len == 0 ? std::string() : std::string(data, len);
}

template <class T>
std::span<const T> items(const UlieGgufValue& v) {
    return {static_cast<const T*>(v.items), v.n_items};
}

Result<GgufValue> to_value(const UlieGgufValue& v) {
    switch (v.kind) {
        case ULIE_GGUF_UINT:
            return GgufValue{v.u};
        case ULIE_GGUF_INT:
            return GgufValue{v.i};
        case ULIE_GGUF_FLOAT:
            return GgufValue{v.f};
        case ULIE_GGUF_BOOL:
            return GgufValue{v.b != 0};
        case ULIE_GGUF_STRING:
            return GgufValue{text(v.str_data, v.str_len)};
        case ULIE_GGUF_ARRAY_UINT: {
            const auto s = items<uint64_t>(v);
            return GgufValue{std::vector<uint64_t>(s.begin(), s.end())};
        }
        case ULIE_GGUF_ARRAY_INT: {
            const auto s = items<int64_t>(v);
            return GgufValue{std::vector<int64_t>(s.begin(), s.end())};
        }
        case ULIE_GGUF_ARRAY_FLOAT: {
            const auto s = items<double>(v);
            return GgufValue{std::vector<double>(s.begin(), s.end())};
        }
        case ULIE_GGUF_ARRAY_BOOL: {
            std::vector<bool> out;
            out.reserve(v.n_items);
            for (const uint8_t b : items<uint8_t>(v)) {
                out.push_back(b != 0);
            }
            return GgufValue{std::move(out)};
        }
        case ULIE_GGUF_ARRAY_STRING: {
            std::vector<std::string> out;
            out.reserve(v.n_items);
            for (const UlieGgufString& s : items<UlieGgufString>(v)) {
                out.push_back(text(s.data, s.len));
            }
            return GgufValue{std::move(out)};
        }
        default:
            return Status::internal("GGUF parser (Rust) returned value kind " +
                                    std::to_string(v.kind));
    }
}

}  // namespace

Result<GgufHeader> parse_gguf_rust(std::span<const std::byte> file) {
    UlieGgufHeader* raw = nullptr;
    // The C API takes bytes as uint8_t; std::byte and uint8_t have the same representation.
    const auto* data = reinterpret_cast<const uint8_t*>(file.data());  // NOLINT: byte view
    const ulie_tok_status s = ulie_gguf_parse(data, file.size(), &raw);
    if (s != ULIE_TOK_OK) {
        return from_shim(s);
    }
    const std::unique_ptr<UlieGgufHeader, HeaderFree> owned(raw);
    GgufHeader h;
    h.version = owned->version;
    h.alignment = owned->alignment;
    h.data_offset = owned->data_offset;
    const std::span<const UlieGgufKv> kvs(owned->kvs, owned->n_kvs);
    h.metadata.reserve(kvs.size());
    for (const UlieGgufKv& kv : kvs) {
        ULIE_ASSIGN_OR_RETURN(GgufValue value, to_value(kv.value));
        h.metadata.push_back({text(kv.key, kv.key_len), std::move(value)});
    }
    const std::span<const UlieGgufTensor> tensors(owned->tensors, owned->n_tensors);
    h.tensors.reserve(tensors.size());
    for (const UlieGgufTensor& t : tensors) {
        if (t.n_dims == 0 || t.n_dims > 4) {
            return Status::internal("GGUF parser (Rust) returned rank " + std::to_string(t.n_dims));
        }
        GgufTensorInfo info;
        info.name = text(t.name, t.name_len);
        info.type = static_cast<GgmlType>(t.ggml_type);
        const std::span<const int64_t> dims(t.dims, t.n_dims);
        info.shape.assign(dims.begin(), dims.end());
        info.offset = t.offset;
        info.nbytes = t.nbytes;
        h.tensors.push_back(std::move(info));
    }
    return h;
}

}  // namespace ulie::loader::detail
