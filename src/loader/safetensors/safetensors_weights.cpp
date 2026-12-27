// SPDX-License-Identifier: Apache-2.0
// safetensors_weights.cpp: resolves a model path, opens single or sharded files, checks the index.

#include "safetensors/safetensors_weights.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "checked_math.h"
#include "common/mapped_file.h"
#include "integrity/pickle_guard.h"
#include "safetensors/safetensors_parser.h"
#include "safetensors/shard_index.h"
#include "ulie/log.h"
#include "ulie/status.h"
#include "ulie/tensor_view.h"

namespace ulie::loader::detail {

namespace {

namespace fs = std::filesystem;

constexpr std::string_view kSingleName = "model.safetensors";
constexpr std::string_view kIndexName = "model.safetensors.index.json";

std::string quote_name(const std::string& name) {
    constexpr size_t kMax = 160;
    return "'" + (name.size() > kMax ? name.substr(0, kMax) + "..." : name) + "'";
}

Status with_file(const fs::path& path, const Status& status) {
    return {status.code(), path.string() + ": " + std::string(status.message())};
}

struct OpenedFile {
    MappedFile map;
    std::vector<TensorInfo> tensors;
};

// One safetensors file: pickle checks, map, strict parse. Tensors get `file_index`.
Result<OpenedFile> open_file(const fs::path& path, MapMode mode, uint32_t file_index) {
    if (has_pickle_extension(path)) {
        return pickle_refusal(path);
    }
    ULIE_ASSIGN_OR_RETURN(MappedFile map, MappedFile::open(path, mode));
    const auto bytes = map.bytes();
    if (has_pickle_magic(bytes.first(std::min<size_t>(bytes.size(), 16)))) {
        return pickle_refusal(path);
    }
    auto header = parse_safetensors(bytes);
    if (!header.ok()) {
        return with_file(path, header.status());
    }
    OpenedFile out{.map = std::move(map), .tensors = std::move(header->tensors)};
    for (TensorInfo& t : out.tensors) {
        t.file_index = file_index;
    }
    return out;
}

Result<std::string> read_index_text(const fs::path& path) {
    std::error_code ec;
    const uintmax_t size = fs::file_size(path, ec);
    if (ec) {
        return Status::not_found(path.string() + ": cannot read: " + ec.message());
    }
    if (size > kMaxIndexBytes) {
        return Status::parse_error(path.string() + ": index is " + std::to_string(size) +
                                   " bytes, over the " + std::to_string(kMaxIndexBytes) +
                                   "-byte limit");
    }
    ULIE_ASSIGN_OR_RETURN(const MappedFile map, MappedFile::open(path, MapMode::kRead));
    const auto bytes = map.bytes();
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

// Cross-checks the merged tensors (sorted by name) against the index.
Status check_against_index(const std::vector<TensorInfo>& tensors,
                           const std::vector<fs::path>& files, const ShardIndex& index,
                           const fs::path& index_path) {
    for (size_t i = 1; i < tensors.size(); ++i) {
        if (tensors[i].name == tensors[i - 1].name) {
            return Status::parse_error(index_path.string() + ": tensor " +
                                       quote_name(tensors[i].name) + " is in both " +
                                       files[tensors[i - 1].file_index].filename().string() +
                                       " and " + files[tensors[i].file_index].filename().string());
        }
    }
    for (const TensorInfo& t : tensors) {
        const std::string shard = files[t.file_index].filename().string();
        const auto it = index.weight_map.find(t.name);
        if (it == index.weight_map.end()) {
            return Status::parse_error(index_path.string() + ": tensor " + quote_name(t.name) +
                                       " in " + shard + " is not in the index");
        }
        if (it->second != shard) {
            return Status::parse_error(
                index_path.string() + ": index lists tensor " + quote_name(t.name) + " in " +
                it->second + ", but that shard does not have it (it is in " + shard + ")");
        }
    }
    // Every index entry now matches a tensor unless the index names more tensors than exist.
    if (index.weight_map.size() != tensors.size()) {
        for (const auto& [name, shard] : index.weight_map) {
            const bool found = std::ranges::binary_search(
                tensors, name, {},
                [](const TensorInfo& t) -> const std::string& { return t.name; });
            if (!found) {
                return Status::parse_error(index_path.string() + ": index lists tensor " +
                                           quote_name(name) + " in " + shard +
                                           ", but that shard does not have it");
            }
        }
    }
    return {};
}

Result<std::unique_ptr<WeightSource>> open_single(const fs::path& path, MapMode mode) {
    ULIE_ASSIGN_OR_RETURN(OpenedFile file, open_file(path, mode, 0));
    std::vector<MappedFile> maps;
    maps.push_back(std::move(file.map));
    return std::unique_ptr<WeightSource>(std::make_unique<SafetensorsWeights>(
        std::vector<fs::path>{path}, std::move(maps), std::move(file.tensors)));
}

Result<std::unique_ptr<WeightSource>> open_sharded(const fs::path& index_path, MapMode mode) {
    ULIE_ASSIGN_OR_RETURN(const std::string text, read_index_text(index_path));
    auto index = parse_shard_index(text);
    if (!index.ok()) {
        return with_file(index_path, index.status());
    }
    std::vector<fs::path> files;
    std::vector<MappedFile> maps;
    std::vector<TensorInfo> tensors;
    for (const std::string& shard : index->shards) {
        const fs::path path = index_path.parent_path() / shard;
        std::error_code ec;
        if (!fs::is_regular_file(path, ec)) {
            return Status::not_found("shard " + shard + " listed in " + index_path.string() +
                                     " is missing (" + path.string() + ")");
        }
        ULIE_ASSIGN_OR_RETURN(OpenedFile file,
                              open_file(path, mode, static_cast<uint32_t>(files.size())));
        files.push_back(path);
        maps.push_back(std::move(file.map));
        tensors.insert(tensors.end(), std::make_move_iterator(file.tensors.begin()),
                       std::make_move_iterator(file.tensors.end()));
    }
    std::ranges::sort(tensors,
                      [](const TensorInfo& a, const TensorInfo& b) { return a.name < b.name; });
    ULIE_RETURN_IF_ERROR(check_against_index(tensors, files, *index, index_path));
    return std::unique_ptr<WeightSource>(std::make_unique<SafetensorsWeights>(
        std::move(files), std::move(maps), std::move(tensors)));
}

// A directory: the index, else model.safetensors, else its only *.safetensors file.
Result<std::unique_ptr<WeightSource>> open_directory(const fs::path& dir, MapMode mode) {
    std::error_code ec;
    if (fs::is_regular_file(dir / kIndexName, ec)) {
        return open_sharded(dir / kIndexName, mode);
    }
    if (fs::is_regular_file(dir / kSingleName, ec)) {
        return open_single(dir / kSingleName, mode);
    }
    std::vector<fs::path> safetensors;
    std::vector<fs::path> pickles;
    for (const fs::directory_entry& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        if (entry.path().extension() == ".safetensors") {
            safetensors.push_back(entry.path());
        } else if (has_pickle_extension(entry.path())) {
            pickles.push_back(entry.path());
        }
    }
    if (ec) {
        return Status::io_error(dir.string() + ": cannot list the folder: " + ec.message());
    }
    if (safetensors.size() == 1) {
        return open_single(safetensors.front(), mode);
    }
    if (safetensors.size() > 1) {
        return Status::not_found(dir.string() + ": found " + std::to_string(safetensors.size()) +
                                 " .safetensors files but no " + std::string(kIndexName) +
                                 " saying how they fit together");
    }
    if (!pickles.empty()) {
        std::ranges::sort(pickles);
        return pickle_refusal(pickles.front());
    }
    return Status::not_found(dir.string() + ": no " + std::string(kSingleName) + ", " +
                             std::string(kIndexName) + " or other .safetensors file");
}

}  // namespace

Result<std::unique_ptr<WeightSource>> SafetensorsWeights::open(const fs::path& path,
                                                               const OpenOptions& options) {
    const auto start = std::chrono::steady_clock::now();
    std::error_code ec;
    const fs::file_status st = fs::status(path, ec);
    Result<std::unique_ptr<WeightSource>> result = Status::not_found(path.string() + ": not found");
    if (fs::is_directory(st)) {
        result = open_directory(path, options.map_mode);
    } else if (fs::is_regular_file(st)) {
        if (path.filename().string().ends_with(".index.json")) {
            result = open_sharded(path, options.map_mode);
        } else {
            result = open_single(path, options.map_mode);
        }
    } else if (fs::exists(st)) {
        result = Status::invalid_argument(path.string() + ": not a file or folder");
    }
    if (result.ok()) {
        const WeightSource& ws = *result.value();
        uint64_t total = 0;
        for (const TensorInfo& t : ws.tensors()) {
            total += t.nbytes;
        }
        const auto ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        global_logger().info("loader", "safetensors opened",
                             {{"path", path.string()},
                              {"files", static_cast<int64_t>(ws.files().size())},
                              {"tensors", static_cast<int64_t>(ws.tensors().size())},
                              {"bytes", static_cast<int64_t>(total)},
                              {"ms", ms}});
    }
    return result;
}

SafetensorsWeights::SafetensorsWeights(std::vector<fs::path> files, std::vector<MappedFile> maps,
                                       std::vector<TensorInfo> tensors)
    : files_(std::move(files)), maps_(std::move(maps)), tensors_(std::move(tensors)) {
}

const TensorInfo* SafetensorsWeights::find(std::string_view name) const noexcept {
    const auto it = std::ranges::lower_bound(
        tensors_, name, {}, [](const TensorInfo& t) -> std::string_view { return t.name; });
    return it != tensors_.end() && it->name == name ? &*it : nullptr;
}

std::span<const std::byte> SafetensorsWeights::bytes(const TensorInfo& info) const noexcept {
    if (info.file_index >= maps_.size()) {
        return {};
    }
    const auto file = maps_[info.file_index].bytes();
    const std::optional<uint64_t> end = core::checked_add(info.offset, info.nbytes);
    if (!end || *end > file.size()) {
        return {};
    }
    return file.subspan(static_cast<size_t>(info.offset), static_cast<size_t>(info.nbytes));
}

void SafetensorsWeights::release(const TensorInfo& info) const noexcept {
    if (!bytes(info).empty()) {
        maps_[info.file_index].drop_pages(static_cast<size_t>(info.offset),
                                          static_cast<size_t>(info.nbytes));
    }
}

Result<TensorView> SafetensorsWeights::view(std::string_view name) const {
    const TensorInfo* info = find(name);
    if (info == nullptr) {
        return Status::not_found("no tensor named " + quote_name(std::string(name)));
    }
    const auto data = bytes(*info);
    // TensorView is a mutable view type; the mapping is read-only and documented as such.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    auto* ptr = const_cast<std::byte*>(data.data());
    return TensorView::make_contiguous(ptr, info->dtype, std::span<const int64_t>(info->shape),
                                       kHostDevice);
}

}  // namespace ulie::loader::detail
