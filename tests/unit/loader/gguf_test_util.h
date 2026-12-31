// SPDX-License-Identifier: Apache-2.0
// gguf_test_util.h: builds GGUF files in memory for the reader tests. Every field can be set to a
// bad value, so each malformed case changes one thing.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ulie::loader::testing {

class GgufBuilder {
public:
    using Bytes = std::vector<std::byte>;

    struct Tensor {
        std::string name;
        std::vector<uint64_t> ne;  // innermost first, as stored
        uint32_t type = 0;
        std::optional<uint64_t> offset{};  // default: packed in order, aligned
        uint64_t nbytes = 0;               // bytes written for it in the data section
        bool sized = true;                 // false: left out when sizing the data section
        Bytes data{};                      // its bytes (at most nbytes); empty: the pattern below
    };

    uint32_t magic = 0x46554747U;
    uint32_t version = 3;
    std::optional<uint64_t> tensor_count;  // default: the real count
    std::optional<uint64_t> kv_count;      // default: the real count
    uint64_t alignment = 32;               // used for padding (set general.alignment to match)
    uint64_t trailing = 0;                 // extra bytes after the last tensor's padding
    // Tensors with fewer dims get outer dims of 1 up to this many. 4 is the form that llama.cpp
    // writes since its pull request 31845 (December 2026).
    size_t min_dims = 0;

    // Raw metadata: key, value type, encoded value.
    void kv(std::string_view key, uint32_t type, const Bytes& value) {
        put_string(kvs_, key);
        put<uint32_t>(kvs_, type);
        kvs_.insert(kvs_.end(), value.begin(), value.end());
        ++n_kv_;
    }

    void kv_u32(std::string_view key, uint32_t v) { kv(key, 4, enc(v)); }

    void kv_i32(std::string_view key, int32_t v) { kv(key, 5, enc(v)); }

    void kv_f32(std::string_view key, float v) { kv(key, 6, enc(v)); }

    void kv_u64(std::string_view key, uint64_t v) { kv(key, 10, enc(v)); }

    void kv_bool(std::string_view key, bool v) { kv(key, 7, enc(static_cast<uint8_t>(v))); }

    void kv_string(std::string_view key, std::string_view v) { kv(key, 8, str(v)); }

    void kv_strings(std::string_view key, const std::vector<std::string>& items) {
        Bytes b = enc(uint32_t{8});
        append(b, enc(static_cast<uint64_t>(items.size())));
        for (const auto& s : items) {
            append(b, str(s));
        }
        kv(key, 9, b);
    }

    void kv_i32s(std::string_view key, const std::vector<int32_t>& items) {
        Bytes b = enc(uint32_t{5});
        append(b, enc(static_cast<uint64_t>(items.size())));
        for (const int32_t v : items) {
            append(b, enc(v));
        }
        kv(key, 9, b);
    }

    void tensor(Tensor t) { tensors_.push_back(std::move(t)); }

    [[nodiscard]] Bytes build() const {
        Bytes out;
        put<uint32_t>(out, magic);
        put<uint32_t>(out, version);
        put<uint64_t>(out, tensor_count.value_or(tensors_.size()));
        put<uint64_t>(out, kv_count.value_or(n_kv_));
        append(out, kvs_);
        uint64_t next = 0;
        std::vector<uint64_t> offsets;
        for (const Tensor& t : tensors_) {
            const uint64_t off = t.offset.value_or(next);
            offsets.push_back(off);
            next = pad(off + t.nbytes);
            put_string(out, t.name);
            const size_t dims = std::max(t.ne.size(), min_dims);
            put<uint32_t>(out, static_cast<uint32_t>(dims));
            for (size_t i = 0; i < dims; ++i) {
                put<uint64_t>(out, i < t.ne.size() ? t.ne[i] : 1);
            }
            put<uint32_t>(out, t.type);
            put<uint64_t>(out, off);
        }
        out.resize(pad(out.size()));
        const size_t data = out.size();
        uint64_t end = 0;
        for (size_t i = 0; i < tensors_.size(); ++i) {
            if (tensors_[i].sized) {
                end = std::max(end, pad(offsets[i] + tensors_[i].nbytes));
            }
        }
        out.resize(data + end + trailing);
        // Tensor bytes: a recognisable pattern (offset & 0xFF) so tests can check what they get.
        for (size_t i = data; i < out.size(); ++i) {
            out[i] = static_cast<std::byte>((i - data) & 0xFFU);
        }
        for (size_t i = 0; i < tensors_.size(); ++i) {
            std::ranges::copy(tensors_[i].data,
                              out.begin() + static_cast<std::ptrdiff_t>(data + offsets[i]));
        }
        return out;
    }

    template <class T>
    static Bytes enc(T v) {
        Bytes b(sizeof(T));
        std::memcpy(b.data(), &v, sizeof(T));
        return b;
    }

    static Bytes str(std::string_view s) {
        Bytes b = enc(static_cast<uint64_t>(s.size()));
        for (const char c : s) {
            b.push_back(static_cast<std::byte>(c));
        }
        return b;
    }

private:
    template <class T>
    static void put(Bytes& out, T v) {
        append(out, enc(v));
    }

    static void put_string(Bytes& out, std::string_view s) { append(out, str(s)); }

    static void append(Bytes& out, const Bytes& more) {
        out.insert(out.end(), more.begin(), more.end());
    }

    [[nodiscard]] uint64_t pad(uint64_t v) const {
        return (v + alignment - 1) / alignment * alignment;
    }

    Bytes kvs_;
    uint64_t n_kv_ = 0;
    std::vector<Tensor> tensors_;
};

}  // namespace ulie::loader::testing
