// SPDX-License-Identifier: Apache-2.0
// gguf_file.cpp: GgufFile: map the file, check it with parse_gguf, look up keys and tensors.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "common/mapped_file.h"
#include "gguf/gguf_parser.h"
#include "ulie/gguf.h"
#include "ulie/printable.h"
#include "ulie/status.h"

namespace ulie::loader {

namespace {

Status with_file(const Status& s, const std::filesystem::path& path) {
    return {s.code(), path.string() + ": " + std::string(s.message())};
}

// The parser names keys and tensors as the file spells them. Here they are escaped, and of a very
// long message the start and the end are kept, because the end holds the reason.
Status escaped(const Status& s) {
    constexpr size_t kKept = 2 * kMaxPrintedBytes;
    const std::string_view m = s.message();
    std::string text = printable(m, m.size() > 2 * kKept ? kKept : m.size());
    if (m.size() > 2 * kKept) {
        text += printable(m.substr(m.size() - kKept), kKept);
    }
    return {s.code(), std::move(text)};
}

}  // namespace

struct GgufFile::State {
    std::filesystem::path path;
    detail::MappedFile file;
    detail::GgufHeader header;
    // Sorted, not hashed: names chosen to share one hash value would make the lookups crawl.
    std::map<std::string_view, size_t> keys{};     // into header.metadata
    std::map<std::string_view, size_t> tensors{};  // into header.tensors
};

GgufFile::GgufFile(std::unique_ptr<State> state) : state_(std::move(state)) {
}

GgufFile::~GgufFile() = default;

Result<std::unique_ptr<GgufFile>> GgufFile::open(const std::filesystem::path& path,
                                                 const OpenOptions& options) {
    auto mapped = detail::MappedFile::open(path, options.map_mode);
    if (!mapped.ok()) {
        return with_file(mapped.status(), path);
    }
    auto header = detail::parse_gguf(mapped->bytes());
    if (!header.ok()) {
        return with_file(escaped(header.status()), path);
    }
    auto state = std::make_unique<State>(State{
        .path = path, .file = std::move(mapped).value(), .header = std::move(header).value()});
    for (size_t i = 0; i < state->header.metadata.size(); ++i) {
        state->keys.emplace(state->header.metadata[i].key, i);
    }
    for (size_t i = 0; i < state->header.tensors.size(); ++i) {
        state->tensors.emplace(state->header.tensors[i].name, i);
    }
    return std::unique_ptr<GgufFile>(new GgufFile(std::move(state)));
}

uint32_t GgufFile::version() const noexcept {
    return state_->header.version;
}

uint64_t GgufFile::alignment() const noexcept {
    return state_->header.alignment;
}

const std::filesystem::path& GgufFile::path() const noexcept {
    return state_->path;
}

std::span<const GgufMetadata> GgufFile::metadata() const noexcept {
    return state_->header.metadata;
}

const GgufValue* GgufFile::find_value(std::string_view key) const noexcept {
    const auto it = state_->keys.find(key);
    return it != state_->keys.end() ? &state_->header.metadata[it->second].value : nullptr;
}

namespace {

Status missing(std::string_view key) {
    return Status::not_found("GGUF metadata has no '" + std::string(key) + "'");
}

Status wrong(std::string_view key, std::string_view want) {
    return Status::invalid_argument("GGUF metadata '" + std::string(key) + "' is not " +
                                    std::string(want));
}

}  // namespace

Result<uint64_t> GgufFile::get_uint(std::string_view key) const {
    const GgufValue* v = find_value(key);
    if (v == nullptr) {
        return missing(key);
    }
    if (const auto* u = std::get_if<uint64_t>(v)) {
        return *u;
    }
    if (const auto* i = std::get_if<int64_t>(v); i != nullptr && *i >= 0) {
        return static_cast<uint64_t>(*i);
    }
    return wrong(key, "a non-negative integer");
}

Result<int64_t> GgufFile::get_int(std::string_view key) const {
    const GgufValue* v = find_value(key);
    if (v == nullptr) {
        return missing(key);
    }
    if (const auto* i = std::get_if<int64_t>(v)) {
        return *i;
    }
    if (const auto* u = std::get_if<uint64_t>(v);
        u != nullptr && *u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return static_cast<int64_t>(*u);
    }
    return wrong(key, "an integer that fits in int64");
}

Result<double> GgufFile::get_float(std::string_view key) const {
    const GgufValue* v = find_value(key);
    if (v == nullptr) {
        return missing(key);
    }
    if (const auto* d = std::get_if<double>(v)) {
        return *d;
    }
    if (const auto* i = std::get_if<int64_t>(v)) {
        return static_cast<double>(*i);
    }
    if (const auto* u = std::get_if<uint64_t>(v)) {
        return static_cast<double>(*u);
    }
    return wrong(key, "a number");
}

Result<bool> GgufFile::get_bool(std::string_view key) const {
    const GgufValue* v = find_value(key);
    if (v == nullptr) {
        return missing(key);
    }
    if (const auto* b = std::get_if<bool>(v)) {
        return *b;
    }
    return wrong(key, "a bool");
}

Result<std::string> GgufFile::get_string(std::string_view key) const {
    const GgufValue* v = find_value(key);
    if (v == nullptr) {
        return missing(key);
    }
    if (const auto* s = std::get_if<std::string>(v)) {
        return *s;
    }
    return wrong(key, "a string");
}

std::span<const GgufTensorInfo> GgufFile::tensors() const noexcept {
    return state_->header.tensors;
}

const GgufTensorInfo* GgufFile::find(std::string_view name) const noexcept {
    const auto it = state_->tensors.find(name);
    return it != state_->tensors.end() ? &state_->header.tensors[it->second] : nullptr;
}

std::span<const std::byte> GgufFile::bytes(const GgufTensorInfo& info) const noexcept {
    const GgufTensorInfo* own = find(info.name);
    if (own != &info) {
        return {};
    }
    return state_->file.bytes().subspan(static_cast<size_t>(info.offset),
                                        static_cast<size_t>(info.nbytes));
}

void GgufFile::release(const GgufTensorInfo& info) const noexcept {
    if (find(info.name) == &info) {
        state_->file.drop_pages(static_cast<size_t>(info.offset), static_cast<size_t>(info.nbytes));
    }
}

}  // namespace ulie::loader
