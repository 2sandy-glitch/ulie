// SPDX-License-Identifier: Apache-2.0
// ulie/loader.h: WeightSource (named, read-only tensors from safetensors files) and file integrity.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ulie/dtype.h"
#include "ulie/status.h"
#include "ulie/tensor_view.h"

// How the loader treats model files (docs/design/modules/loader.md, ADR-0010, ADR-0020):
// - Model files are hostile input. Every safetensors header is checked strictly before any tensor
//   is handed out; a bad file is an error Status naming the file and the tensor, never a crash.
// - Pickle checkpoints (.bin, .pt, .pth, .ckpt, .pkl, or pickle/zip magic bytes) are refused.
//   Nothing in a model file is ever executed.
// - Files are memory-mapped read-only; tensors are views into the mapping, never copies. If
//   mapping fails the file is read into memory instead (logged at warn).
// - Little-endian hosts only. On a big-endian host every open returns kUnsupported.

namespace ulie::loader {

// One tensor of a checkpoint. Offsets are absolute byte positions in the file named by
// WeightSource::files()[file_index].
struct TensorInfo {
    std::string name;
    DType dtype = DType::kF32;
    std::vector<int64_t> shape;  // rank <= kMaxRank, every dim >= 0
    uint64_t offset = 0;         // first byte of the tensor data in its file
    uint64_t nbytes = 0;         // == product(shape) * dtype_size(dtype)
    uint32_t file_index = 0;     // index into WeightSource::files()
};

// How file bytes reach memory.
enum class MapMode : uint8_t {
    kMapOrRead = 0,  // mmap; if that fails, read into memory and log a warning (default)
    kRead = 1,       // always read into memory (tests the fallback; also for odd file systems)
};

struct OpenOptions {
    MapMode map_mode = MapMode::kMapOrRead;
};

// Named, read-only model weights. Immutable after open, so any number of threads may read it.
class WeightSource {
public:
    // Opens safetensors weights. `path` may be:
    // - a directory holding model.safetensors.index.json (sharded) or model.safetensors, or a
    //   single *.safetensors file;
    // - a *.safetensors file;
    // - a model.safetensors.index.json file.
    // Errors: kNotFound (missing path or shard), kUnsupported (pickle checkpoint, unsupported
    // dtype, big-endian host), kParseError (malformed header or index), kOutOfRange (offsets or
    // sizes that do not fit), kIoError (read or map failure). Messages name the file and tensor.
    static Result<std::unique_ptr<WeightSource>> open_safetensors(const std::filesystem::path& path,
                                                                  const OpenOptions& options = {});

    WeightSource(const WeightSource&) = delete;
    WeightSource& operator=(const WeightSource&) = delete;
    WeightSource(WeightSource&&) = delete;
    WeightSource& operator=(WeightSource&&) = delete;
    virtual ~WeightSource() = default;

    // All tensors, sorted by name. Names are unique across all files.
    [[nodiscard]] virtual std::span<const TensorInfo> tensors() const noexcept = 0;

    // The tensor called `name`, or nullptr.
    [[nodiscard]] virtual const TensorInfo* find(std::string_view name) const noexcept = 0;

    // The tensor's bytes in the mapping; empty when `info` does not belong to this source.
    [[nodiscard]] virtual std::span<const std::byte> bytes(
        const TensorInfo& info) const noexcept = 0;

    // A hint that the caller has read this tensor and does not need it in memory now (RFC-0006):
    // the pages of a mapped file leave the process's resident set and stay in the OS page cache.
    // bytes() keeps working; reading it again maps the pages back in. Does nothing for files read
    // into memory, on systems without such a hint, or when `info` does not belong to this source.
    virtual void release(const TensorInfo& info) const noexcept { static_cast<void>(info); }

    // A host TensorView (device kHostDevice) of the tensor, without copying. The memory is
    // read-only (writing through the view faults) and lives as long as this WeightSource. Data is
    // not guaranteed to be aligned to the element size; consumers that need alignment check it.
    // Errors: kNotFound for an unknown name.
    [[nodiscard]] virtual Result<TensorView> view(std::string_view name) const = 0;

    // The files the tensors come from, in file_index order.
    [[nodiscard]] virtual std::span<const std::filesystem::path> files() const noexcept = 0;

protected:
    WeightSource() = default;
};

// ---- Integrity (ADR-0020 decision 7, NFR-S10) --------------------------------------------------

// Lower-case hex SHA-256 of a file's contents.
Result<std::string> sha256_file(const std::filesystem::path& path);

// OK when the file's SHA-256 equals `expected_hex` (64 hex digits, any case). A mismatch is
// kInvalidArgument naming the file and both digests; a malformed digest is kInvalidArgument.
Status verify_file(const std::filesystem::path& path, std::string_view expected_hex);

// One file of a pinned model revision.
struct ManifestFile {
    std::string path;    // relative to the snapshot directory; no "..", no absolute paths
    std::string sha256;  // lower-case hex
    uint64_t size = 0;
};

// The files of one Hugging Face repo at one commit. JSON form:
// {"repo": "Qwen/Qwen3-0.6B", "revision": "<40 hex>", "files": [{"path", "sha256", "size"}]}
struct ModelManifest {
    std::string repo;
    std::string revision;  // full 40-digit commit hash (NFR-S09)
    std::vector<ManifestFile> files;
};

// Strict parse: unknown or duplicate keys, a short revision, a bad digest or an unsafe path are
// kParseError.
Result<ModelManifest> parse_model_manifest(std::string_view json_text);
Result<ModelManifest> read_model_manifest(const std::filesystem::path& path);

// Checks every manifest file under `dir`: it exists, its size matches, then its SHA-256 matches.
// The first failure is returned (kNotFound or kInvalidArgument), naming the file.
Status verify_model_files(const std::filesystem::path& dir, const ModelManifest& manifest);

}  // namespace ulie::loader
