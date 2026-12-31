// SPDX-License-Identifier: Apache-2.0
// ulie/gguf.h: GgufFile, a strict reader of GGUF v2 and v3 files (llama.cpp's single-file format):
// header, metadata, tensor index and tensor bytes (T41, ADR-0010, ADR-0020).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "ulie/loader.h"
#include "ulie/status.h"

// How the reader treats a GGUF file (the same rules as safetensors, ADR-0020):
// - The file is hostile input. The whole header and tensor index are checked before anything is
//   handed out; a bad file is an error Status naming the file and the key or tensor, never a crash.
// - Caps: header (everything before the data section) <= 100 MB, <= 2^20 tensors, <= 2^20 metadata
//   keys, keys <= 65535 bytes, strings <= 16 MiB, arrays <= 2^24 items, no nested arrays, tensor
//   names < 64 bytes, rank 1..4, every dim >= 1. All size arithmetic is checked for overflow.
// - Tensors start on the file's alignment (general.alignment, a power of two, default 32), lie
//   inside the data section, do not overlap, and leave only alignment padding between them.
// - Unknown ggml type ids and unknown metadata value types are kUnsupported. A known type the
//   CPU cannot dequantise yet still opens; the model loader refuses it later.
// - The file is memory-mapped read-only (read into memory if mapping fails). Little-endian only.

namespace ulie::loader {

// ggml tensor types by their GGUF id. Only the ids ULIE knows the block layout of are listed;
// any other id is refused when a file is opened.
enum class GgmlType : uint32_t {
    kF32 = 0,
    kF16 = 1,
    kQ4_0 = 2,
    kQ4_1 = 3,
    kQ5_0 = 6,
    kQ5_1 = 7,
    kQ8_0 = 8,
    kQ8_1 = 9,
    kQ2_K = 10,
    kQ3_K = 11,
    kQ4_K = 12,
    kQ5_K = 13,
    kQ6_K = 14,
    kQ8_K = 15,
    kI8 = 24,
    kI16 = 25,
    kI32 = 26,
    kI64 = 27,
    kF64 = 28,
    kBF16 = 30,
};

// Elements per block and bytes per block (1 and the element size for plain types).
struct GgmlBlock {
    uint32_t elements = 0;
    uint32_t bytes = 0;
};

// The layout of a known type; elements == 0 for an id ULIE does not know.
[[nodiscard]] GgmlBlock ggml_block(uint32_t type_id) noexcept;

// "F32", "Q4_K", ...; "unknown" for an id ULIE does not know.
[[nodiscard]] std::string_view ggml_type_name(uint32_t type_id) noexcept;

// One tensor of a GGUF file.
struct GgufTensorInfo {
    std::string name;
    GgmlType type = GgmlType::kF32;
    // Row-major shape, outermost dimension first, like safetensors and PyTorch. (GGUF stores the
    // dims innermost first; the reader reverses them.) The last dim is a multiple of the block
    // size. Outer dims of 1 are left out, down to one dim: in ggml every tensor has four dims, and
    // files differ in how many of them they store. So a weight of shape [1, n] is [n] here.
    std::vector<int64_t> shape;
    uint64_t offset = 0;  // absolute byte position of the data in the file
    uint64_t nbytes = 0;  // whole blocks: product(shape) / block elements * block bytes
};

// One metadata value. Integers keep their sign class (unsigned in uint64_t, signed in int64_t),
// floats widen to double, arrays hold one kind of item.
using GgufValue = std::variant<uint64_t, int64_t, double, bool, std::string, std::vector<uint64_t>,
                               std::vector<int64_t>, std::vector<double>, std::vector<bool>,
                               std::vector<std::string>>;

struct GgufMetadata {
    std::string key;
    GgufValue value;
};

class GgufFile {
public:
    // Opens and checks a .gguf file. Errors: kNotFound (no file), kUnsupported (unknown type id or
    // value type, version 1 or > 3, big-endian host), kParseError (bad magic, truncated or
    // malformed header, duplicate key or tensor), kOutOfRange (caps, overflow, offsets outside the
    // data section, misaligned or overlapping tensors), kIoError. Messages name the file.
    static Result<std::unique_ptr<GgufFile>> open(const std::filesystem::path& path,
                                                  const OpenOptions& options = {});

    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;
    GgufFile(GgufFile&&) = delete;
    GgufFile& operator=(GgufFile&&) = delete;
    ~GgufFile();

    [[nodiscard]] uint32_t version() const noexcept;
    [[nodiscard]] uint64_t alignment() const noexcept;
    [[nodiscard]] const std::filesystem::path& path() const noexcept;

    // All metadata in file order, and lookup by key (nullptr when absent).
    [[nodiscard]] std::span<const GgufMetadata> metadata() const noexcept;
    [[nodiscard]] const GgufValue* find_value(std::string_view key) const noexcept;

    // Typed lookups. kNotFound when the key is absent; kInvalidArgument when the value has another
    // type, or an integer does not fit (a negative value for get_uint, say).
    [[nodiscard]] Result<uint64_t> get_uint(std::string_view key) const;
    [[nodiscard]] Result<int64_t> get_int(std::string_view key) const;
    [[nodiscard]] Result<double> get_float(std::string_view key) const;  // any number
    [[nodiscard]] Result<bool> get_bool(std::string_view key) const;
    [[nodiscard]] Result<std::string> get_string(std::string_view key) const;

    // Tensors in file order, and lookup by name (nullptr when absent).
    [[nodiscard]] std::span<const GgufTensorInfo> tensors() const noexcept;
    [[nodiscard]] const GgufTensorInfo* find(std::string_view name) const noexcept;

    // The tensor's bytes in the mapping; empty when `info` is not one of this file's tensors.
    [[nodiscard]] std::span<const std::byte> bytes(const GgufTensorInfo& info) const noexcept;

    // Hint: the tensor's bytes are not needed in memory now, as WeightSource::release (RFC-0006).
    // They stay readable.
    void release(const GgufTensorInfo& info) const noexcept;

private:
    struct State;
    explicit GgufFile(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}  // namespace ulie::loader
