// SPDX-License-Identifier: Apache-2.0
// model_manifest.cpp: strict parse of a pinned-revision manifest and checks of the files it lists.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include <nlohmann/json.hpp>

#include "common/mapped_file.h"
#include "common/strict_json.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace ulie::loader {

namespace {

namespace fs = std::filesystem;

constexpr size_t kMaxManifestBytes = 4ULL * 1024 * 1024;
constexpr int kMaxManifestDepth = 8;

bool is_lower_hex_digit(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

bool is_hex(std::string_view s, size_t digits) {
    return s.size() == digits && std::ranges::all_of(s, is_lower_hex_digit);
}

// Relative, inside the snapshot: no absolute paths, drive letters, backslashes or "..".
bool is_safe_relative_path(const std::string& path) {
    if (path.empty() || path.front() == '/' || path.find('\\') != std::string::npos ||
        path.find(':') != std::string::npos) {
        return false;
    }
    const fs::path parts(path);
    return std::ranges::none_of(parts,
                                [](const fs::path& part) { return part == ".." || part == "."; });
}

Status check_keys(const nlohmann::json& obj, std::initializer_list<std::string_view> allowed,
                  std::string_view where) {
    for (const auto& [key, value] : obj.items()) {
        bool known = false;
        for (const std::string_view a : allowed) {
            known = known || key == a;
        }
        if (!known) {
            return Status::parse_error("unknown key \"" + key.substr(0, 64) + "\" in " +
                                       std::string(where));
        }
    }
    for (const std::string_view a : allowed) {
        if (!obj.contains(a)) {
            return Status::parse_error("missing " + std::string(a) + " in " + std::string(where));
        }
    }
    return {};
}

Result<ManifestFile> parse_file_entry(const nlohmann::json& entry, size_t i) {
    const std::string where = "files[" + std::to_string(i) + "]";
    if (!entry.is_object()) {
        return Status::parse_error(where + " must be an object");
    }
    ULIE_RETURN_IF_ERROR(check_keys(entry, {"path", "sha256", "size"}, where));
    const auto& path = entry.at("path");
    const auto& sha = entry.at("sha256");
    const auto& size = entry.at("size");
    if (!path.is_string() || !is_safe_relative_path(path.get_ref<const std::string&>())) {
        return Status::parse_error(where +
                                   ": unsafe path (must be relative, inside the model "
                                   "folder, without \"..\")");
    }
    if (!sha.is_string() || !is_hex(sha.get_ref<const std::string&>(), 64)) {
        return Status::parse_error(where + ": sha256 must be 64 lower-case hex digits");
    }
    if (!size.is_number_unsigned()) {
        return Status::parse_error(where + ": size must be a non-negative integer");
    }
    return ManifestFile{.path = path.get<std::string>(),
                        .sha256 = sha.get<std::string>(),
                        .size = size.get<uint64_t>()};
}

}  // namespace

Result<ModelManifest> parse_model_manifest(std::string_view json_text) {
    ULIE_ASSIGN_OR_RETURN(
        const nlohmann::json root,
        detail::parse_strict_json(json_text, kMaxManifestBytes, kMaxManifestDepth));
    if (!root.is_object()) {
        return Status::parse_error("manifest must be a JSON object");
    }
    ULIE_RETURN_IF_ERROR(check_keys(root, {"repo", "revision", "files"}, "the manifest"));
    const auto& repo = root.at("repo");
    const auto& revision = root.at("revision");
    const auto& files = root.at("files");
    if (!repo.is_string() || repo.get_ref<const std::string&>().empty()) {
        return Status::parse_error("repo must be a non-empty string");
    }
    if (!revision.is_string() || !is_hex(revision.get_ref<const std::string&>(), 40)) {
        return Status::parse_error(
            "revision must be a full 40-digit commit hash (lower-case hex), not a branch name");
    }
    if (!files.is_array()) {
        return Status::parse_error("files must be an array");
    }
    ModelManifest out{
        .repo = repo.get<std::string>(), .revision = revision.get<std::string>(), .files = {}};
    std::set<std::string> seen;
    for (size_t i = 0; i < files.size(); ++i) {
        ULIE_ASSIGN_OR_RETURN(ManifestFile file, parse_file_entry(files[i], i));
        if (!seen.insert(file.path).second) {
            return Status::parse_error("file " + file.path + " is listed twice");
        }
        out.files.push_back(std::move(file));
    }
    return out;
}

Result<ModelManifest> read_model_manifest(const fs::path& path) {
    std::error_code ec;
    const uintmax_t size = fs::file_size(path, ec);
    if (ec) {
        return Status::not_found(path.string() + ": cannot read the manifest: " + ec.message());
    }
    if (size > kMaxManifestBytes) {
        return Status::parse_error(path.string() + ": manifest is too large");
    }
    ULIE_ASSIGN_OR_RETURN(const detail::MappedFile file,
                          detail::MappedFile::open(path, MapMode::kRead));
    const auto bytes = file.bytes();
    auto manifest = parse_model_manifest(
        std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
    if (!manifest.ok()) {
        return Status(manifest.status().code(),
                      path.string() + ": " + std::string(manifest.status().message()));
    }
    return manifest;
}

Status verify_model_files(const fs::path& dir, const ModelManifest& manifest) {
    // Sizes first: cheap, and a wrong size needs no hashing.
    for (const ManifestFile& f : manifest.files) {
        const fs::path path = dir / f.path;
        std::error_code ec;
        const uintmax_t size = fs::file_size(path, ec);
        if (ec) {
            return Status::not_found(path.string() + ": missing (" + manifest.repo + "@" +
                                     manifest.revision + " lists it)");
        }
        if (size != f.size) {
            return Status::invalid_argument(path.string() + ": size " + std::to_string(size) +
                                            ", expected " + std::to_string(f.size) + " for " +
                                            manifest.repo + "@" + manifest.revision);
        }
    }
    for (const ManifestFile& f : manifest.files) {
        ULIE_RETURN_IF_ERROR(verify_file(dir / f.path, f.sha256));
    }
    return {};
}

}  // namespace ulie::loader
