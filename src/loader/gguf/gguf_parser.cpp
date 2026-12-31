// SPDX-License-Identifier: Apache-2.0
// gguf_parser.cpp: the strict GGUF v2/v3 parser in C++ (parse_gguf_cpp; the safe-Rust twin is
// gguf_parser_rust.cpp, RFC-0004). Layout (little-endian):
//   magic "GGUF", u32 version, u64 tensor_count, u64 kv_count,
//   kv_count x (string key, u32 value_type, value),
//   tensor_count x (string name, u32 n_dims, n_dims x u64 ne, u32 ggml_type, u64 offset),
//   padding to the alignment, then the data section (offsets are relative to its start).
// A string is a u64 length and that many bytes. An array is a u32 item type, a u64 count and
// the items. ne[0] is the innermost (contiguous) dimension.

#include "gguf/gguf_parser.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "checked_math.h"
#include "gguf/gguf_cursor.h"
#include "gguf/gguf_metadata.h"
#include "ulie/gguf.h"
#include "ulie/status.h"

namespace ulie::loader::detail {

namespace {

std::optional<uint64_t> align_up(uint64_t v, uint64_t alignment) {
    const auto padded = core::checked_add(v, alignment - 1);
    if (!padded) {
        return std::nullopt;
    }
    return *padded / alignment * alignment;
}

Status read_tensor_index(Cursor& c, uint64_t count, GgufHeader& h) {
    // Sorted, not hashed: the names come from the file, and names chosen to share one std::hash
    // value would make every insert walk all earlier ones (hours for 2^20 tensors).
    std::set<std::string> seen;
    h.tensors.reserve(static_cast<size_t>(std::min<uint64_t>(count, c.left() / 32)));
    for (uint64_t i = 0; i < count; ++i) {
        GgufTensorInfo t;
        ULIE_ASSIGN_OR_RETURN(t.name, c.read_string("tensor name", kGgufMaxNameBytes));
        if (t.name.empty()) {
            return Status::parse_error("tensor " + std::to_string(i) + " has an empty name");
        }
        if (!seen.insert(t.name).second) {
            return Status::parse_error("duplicate tensor '" + t.name + "'");
        }
        const auto fail = [&t](const Status& s) {
            return Status(s.code(), "tensor '" + t.name + "': " + std::string(s.message()));
        };
        ULIE_ASSIGN_OR_RETURN(const uint32_t n_dims, c.read<uint32_t>("tensor rank"));
        if (n_dims == 0 || n_dims > kGgufMaxDims) {
            return fail(Status::out_of_range("rank " + std::to_string(n_dims) + " is not 1..4"));
        }
        std::vector<uint64_t> ne(n_dims);
        uint64_t numel = 1;
        for (uint64_t& d : ne) {
            ULIE_ASSIGN_OR_RETURN(d, c.read<uint64_t>("tensor dim"));
            const auto product = core::checked_mul(numel, d);
            if (d == 0 || d > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
                !product) {
                return fail(Status::out_of_range("dim " + std::to_string(d) +
                                                 " is 0 or makes the size overflow"));
            }
            numel = *product;
        }
        ULIE_ASSIGN_OR_RETURN(const uint32_t type_id, c.read<uint32_t>("tensor type"));
        const GgmlBlock block = ggml_block(type_id);
        if (block.elements == 0) {
            return fail(Status::unsupported("unknown ggml type id " + std::to_string(type_id)));
        }
        if (ne[0] % block.elements != 0) {
            return fail(Status::out_of_range("innermost dim " + std::to_string(ne[0]) +
                                             " is not a multiple of the " +
                                             std::string(ggml_type_name(type_id)) + " block of " +
                                             std::to_string(block.elements)));
        }
        const auto nbytes = core::checked_mul(numel / block.elements, uint64_t{block.bytes});
        if (!nbytes) {
            return fail(Status::out_of_range("byte size overflows"));
        }
        ULIE_ASSIGN_OR_RETURN(t.offset, c.read<uint64_t>("tensor offset"));
        t.type = static_cast<GgmlType>(type_id);
        t.nbytes = *nbytes;
        // GGUF has no rank: in ggml every tensor has four dims, and a file leaves out none, some or
        // all of the outer ones of 1. Without them, a shape has one form.
        while (ne.size() > 1 && ne.back() == 1) {
            ne.pop_back();
        }
        t.shape.assign(ne.rbegin(), ne.rend());  // outermost first
        h.tensors.push_back(std::move(t));
    }
    return {};
}

// Offsets: aligned, inside the data section, in order with only alignment padding between
// tensors and after the last one. Turns the offsets absolute.
Status check_data_section(uint64_t file_size, GgufHeader& h) {
    std::vector<GgufTensorInfo*> by_offset;
    by_offset.reserve(h.tensors.size());
    for (GgufTensorInfo& t : h.tensors) {
        if (t.offset % h.alignment != 0) {
            return Status::out_of_range("tensor '" + t.name + "': offset " +
                                        std::to_string(t.offset) + " is not a multiple of " +
                                        std::to_string(h.alignment));
        }
        by_offset.push_back(&t);
    }
    // Stable, so of two tensors at one offset the message always names the later one in the file.
    std::ranges::stable_sort(by_offset, {}, &GgufTensorInfo::offset);
    const uint64_t data_size = file_size - h.data_offset;
    uint64_t expect = 0;  // where the next tensor must start: the previous end, aligned
    for (GgufTensorInfo* t : by_offset) {
        if (t->offset != expect) {
            return Status::out_of_range(
                "tensor '" + t->name + "': offset " + std::to_string(t->offset) +
                (t->offset < expect ? " overlaps the previous tensor" : " leaves a gap") +
                " (expected " + std::to_string(expect) + ")");
        }
        const auto end = core::checked_add(t->offset, t->nbytes);
        if (!end || *end > data_size) {
            return Status::out_of_range("tensor '" + t->name + "' ends past the end of the file");
        }
        const auto next = align_up(*end, h.alignment);
        if (!next) {
            return Status::out_of_range("tensor '" + t->name + "': offset overflows");
        }
        expect = *next;
        t->offset += h.data_offset;
    }
    if (data_size > expect) {
        return Status::out_of_range(std::to_string(data_size - expect) +
                                    " bytes after the last tensor");
    }
    return {};
}

}  // namespace

Result<GgufHeader> parse_gguf_cpp(std::span<const std::byte> file) {
    if constexpr (std::endian::native != std::endian::little) {
        return Status::unsupported("GGUF needs a little-endian host");
    }
    Cursor c(file, kGgufMaxHeaderBytes);
    ULIE_ASSIGN_OR_RETURN(const uint32_t magic, c.read<uint32_t>("magic"));
    if (magic != 0x46554747U) {  // "GGUF"
        return Status::parse_error("bad magic: not a GGUF file");
    }
    GgufHeader h;
    ULIE_ASSIGN_OR_RETURN(h.version, c.read<uint32_t>("version"));
    if (h.version == 1) {
        return Status::unsupported("GGUF version 1 (32-bit counts) is not supported; convert it");
    }
    if (h.version != 2 && h.version != 3) {
        return Status::unsupported("GGUF version " + std::to_string(h.version) +
                                   " is not supported (2 and 3 are; a big-endian file also "
                                   "shows up here)");
    }
    ULIE_ASSIGN_OR_RETURN(const uint64_t n_tensors, c.read<uint64_t>("tensor count"));
    ULIE_ASSIGN_OR_RETURN(const uint64_t n_keys, c.read<uint64_t>("metadata count"));
    if (n_tensors > kGgufMaxTensors) {
        return Status::out_of_range("tensor count " + std::to_string(n_tensors) +
                                    " is over the cap of " + std::to_string(kGgufMaxTensors));
    }
    if (n_keys > kGgufMaxKeys) {
        return Status::out_of_range("metadata count " + std::to_string(n_keys) +
                                    " is over the cap of " + std::to_string(kGgufMaxKeys));
    }
    ULIE_RETURN_IF_ERROR(read_gguf_metadata(c, n_keys, h));
    ULIE_RETURN_IF_ERROR(read_tensor_index(c, n_tensors, h));
    const auto data_offset = align_up(c.pos(), h.alignment);
    if (!data_offset || *data_offset > file.size()) {
        return Status::parse_error("truncated: the data section starts past the end of the file");
    }
    h.data_offset = *data_offset;
    ULIE_RETURN_IF_ERROR(check_data_section(file.size(), h));
    return h;
}

}  // namespace ulie::loader::detail
