// SPDX-License-Identifier: Apache-2.0
// shard_index.h: ShardIndex, the parsed model.safetensors.index.json of a sharded checkpoint.
#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "ulie/status.h"

namespace ulie::loader::detail {

inline constexpr size_t kMaxIndexBytes = 64ULL * 1024 * 1024;
inline constexpr size_t kMaxShardCount = 10000;

struct ShardIndex {
    std::map<std::string, std::string> weight_map;  // tensor name -> shard file name
    std::vector<std::string> shards;                // distinct shard file names, sorted
};

// Strict parse of the index text: a JSON object with an optional "metadata" object and a
// non-empty "weight_map" object of string values; no other keys, no duplicate keys. Every shard
// name must be a plain "*.safetensors" file name (no directories, "..", or drive letters), so an
// index can never point outside its own folder. Errors are kParseError; messages do not name the
// index file (the caller adds it).
Result<ShardIndex> parse_shard_index(std::string_view text);

}  // namespace ulie::loader::detail
