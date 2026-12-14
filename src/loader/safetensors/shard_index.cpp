// SPDX-License-Identifier: Apache-2.0
// shard_index.cpp: strict parse of model.safetensors.index.json.

#include "safetensors/shard_index.h"

#include <set>
#include <string>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

#include "common/strict_json.h"
#include "ulie/status.h"

namespace ulie::loader::detail {

namespace {

constexpr int kMaxIndexDepth = 16;
constexpr size_t kMaxFileName = 255;

bool is_plain_safetensors_name(const std::string& name) {
    constexpr std::string_view kExt = ".safetensors";
    if (name.size() <= kExt.size() || name.size() > kMaxFileName || !name.ends_with(kExt)) {
        return false;
    }
    for (const char c : name) {
        if (c == '/' || c == '\\' || c == ':' || c == '\0') {
            return false;
        }
    }
    return name != "." && name != ".." && name.front() != '.';
}

std::string quote_name(const std::string& name) {
    constexpr size_t kMax = 160;
    return "'" + (name.size() > kMax ? name.substr(0, kMax) + "..." : name) + "'";
}

}  // namespace

Result<ShardIndex> parse_shard_index(std::string_view text) {
    ULIE_ASSIGN_OR_RETURN(const nlohmann::json root,
                          parse_strict_json(text, kMaxIndexBytes, kMaxIndexDepth));
    if (!root.is_object()) {
        return Status::parse_error("index must be a JSON object");
    }
    for (const auto& [key, value] : root.items()) {
        if (key == "metadata") {
            if (!value.is_object()) {
                return Status::parse_error("index metadata must be an object");
            }
        } else if (key != "weight_map") {
            return Status::parse_error("unknown key \"" + key.substr(0, 64) + "\" in the index");
        }
    }
    const auto map = root.find("weight_map");
    if (map == root.end()) {
        return Status::parse_error("missing weight_map");
    }
    if (!map->is_object()) {
        return Status::parse_error("weight_map must be an object of tensor name to file name");
    }
    if (map->empty()) {
        return Status::parse_error("weight_map is empty");
    }
    ShardIndex out;
    std::set<std::string> shards;
    for (const auto& [name, file] : map->items()) {
        if (!file.is_string()) {
            return Status::parse_error("weight_map value for " + quote_name(name) +
                                       " must be a file name string");
        }
        const auto& file_name = file.get_ref<const std::string&>();
        if (!is_plain_safetensors_name(file_name)) {
            return Status::parse_error("weight_map value for " + quote_name(name) + " (" +
                                       quote_name(file_name) +
                                       ") must be a plain *.safetensors file name in the same "
                                       "folder");
        }
        shards.insert(file_name);
        out.weight_map.emplace(name, file_name);
    }
    if (shards.size() > kMaxShardCount) {
        return Status::parse_error("index names " + std::to_string(shards.size()) +
                                   " shards, over the limit of " + std::to_string(kMaxShardCount));
    }
    out.shards.assign(shards.begin(), shards.end());
    return out;
}

}  // namespace ulie::loader::detail
