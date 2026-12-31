// SPDX-License-Identifier: Apache-2.0
// gguf_seed_corpus_test.cpp: every seed of the GGUF fuzz targets (tests/fuzz/corpus/gguf/, written
// by tests/fuzz/make_gguf_seeds.py) gives its expected error class in both header parsers, and the
// two agree on tables and messages. Some bad_* seeds repeat a published vulnerability of another
// GGUF reader (#92); here those patterns are checked on every system, not only where the fuzzers
// run.

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "gguf/gguf_parser.h"
#include "gguf_parser_compare.h"
#include "ulie/status.h"

namespace {

namespace fs = std::filesystem;
using ulie::ErrorCode;

constexpr ErrorCode kOk = ErrorCode::kOk;
constexpr ErrorCode kParse = ErrorCode::kParseError;
constexpr ErrorCode kRange = ErrorCode::kOutOfRange;
constexpr ErrorCode kUnsupported = ErrorCode::kUnsupported;

const std::map<std::string, ErrorCode>& expected() {
    static const std::map<std::string, ErrorCode> table = {
        {"valid_empty", kOk},
        {"valid_model", kOk},
        {"valid_all_values", kOk},
        {"valid_all_tensor_types", kOk},
        {"valid_version_2", kOk},
        {"valid_rank_4", kOk},
        {"valid_model_four_dims", kOk},
        {"valid_dims_all_one", kOk},
        {"valid_outer_dim_one", kOk},
        {"valid_inner_dim_one", kOk},
        {"valid_alignment_1", kOk},
        {"valid_alignment_64", kOk},
        {"valid_offsets_out_of_order", kOk},
        {"valid_no_final_padding", kOk},
        {"valid_name_63_bytes", kOk},
        {"valid_name_nul", kOk},
        {"valid_key_characters", kOk},
        {"valid_string_ends_the_file", kOk},
        {"valid_empty_strings_end_the_file", kOk},
        {"bad_kv_count_wraps", kRange},  // CVE-2024-25664, CVE-2024-23605
        {"bad_kv_count_over_cap", kRange},
        {"bad_kv_count_at_cap", kParse},     // allowed, but the file ends first
        {"bad_tensor_count_wraps", kRange},  // CVE-2024-25666, CVE-2024-21836
        {"bad_tensor_count_over_cap", kRange},
        {"bad_tensor_count_at_cap", kParse},
        {"bad_key_length_wraps", kRange},  // CVE-2024-25665, CVE-2024-23496
        {"bad_string_length_wraps", kRange},
        {"bad_string_length_over_cap", kRange},
        {"bad_string_length_at_cap", kParse},
        {"bad_name_length_wraps", kRange},
        {"bad_array_count_wraps", kRange},         // CVE-2024-25667, CVE-2024-21825
        {"bad_string_array_count_wraps", kRange},  // CVE-2024-25668
        {"bad_array_count_over_cap", kRange},
        {"bad_array_count_lies", kParse},
        {"bad_string_array_count_lies", kParse},
        {"bad_array_string_over_cap", kRange},
        {"bad_array_string_at_cap", kParse},
        {"bad_array_item_type", kUnsupported},
        {"bad_array_item_type_max", kUnsupported},
        {"bad_array_nested", kUnsupported},
        {"bad_rank_5", kRange},  // CVE-2024-21802
        {"bad_rank_max", kRange},
        {"bad_rank_0", kRange},
        {"bad_dim_0", kRange},
        {"bad_dim_0_of_four", kRange},
        {"bad_outer_dim_0", kRange},
        {"bad_outer_dims_of_one", kRange},
        {"bad_dim_over_int64", kRange},
        {"bad_dims_product_wraps", kRange},
        {"bad_byte_size_wraps", kRange},
        {"bad_sizes_sum_wraps", kRange},     // CVE-2025-53630
        {"bad_sizes_sum_near_max", kRange},  // CVE-2026-27940
        {"bad_size_padding_wraps", kRange},  // CVE-2026-116840
        {"bad_offset_plus_size_wraps", kRange},
        {"bad_offset_past_end", kRange},
        {"bad_offset_near_max", kRange},
        {"bad_offset_misaligned", kRange},
        {"bad_offsets_overlap", kRange},
        {"bad_offsets_equal", kRange},
        {"bad_offsets_gap", kRange},
        {"bad_data_truncated", kRange},
        {"bad_trailing_bytes", kRange},
        {"bad_alignment_0", kRange},
        {"bad_alignment_3", kRange},
        {"bad_alignment_top_bit", kRange},
        {"bad_alignment_over_cap", kRange},
        {"bad_alignment_at_cap", kParse},
        {"bad_alignment_type", kParse},
        {"bad_magic", kParse},
        {"bad_version_1", kUnsupported},
        {"bad_version_4", kUnsupported},
        {"bad_version_big_endian", kUnsupported},
        {"bad_value_type", kUnsupported},
        {"bad_bool", kParse},
        {"bad_key_empty", kParse},
        {"bad_key_not_ascii", kParse},
        {"bad_key_control", kParse},
        {"bad_key_delete", kParse},
        {"bad_key_nul", kParse},
        {"bad_key_over_cap", kRange},
        {"bad_key_at_cap", kParse},
        {"bad_key_duplicate", kParse},
        {"bad_name_empty", kParse},
        {"bad_name_64_bytes", kRange},
        {"bad_name_duplicate", kParse},
        {"bad_tensor_type_removed", kUnsupported},
        {"bad_tensor_type_unknown", kUnsupported},
        {"bad_block_multiple", kRange},
        {"bad_index_truncated", kParse},
    };
    return table;
}

std::vector<std::byte> read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<std::byte> bytes(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        bytes[i] = static_cast<std::byte>(text[i]);
    }
    return bytes;
}

TEST(GgufSeedCorpus, EverySeedGivesItsErrorClassInBothParsers) {
    std::map<std::string, fs::path> seeds;
    for (const auto& entry :
         fs::directory_iterator(fs::path(ULIE_SOURCE_DIR) / "tests/fuzz/corpus/gguf")) {
        seeds.emplace(entry.path().filename().string(), entry.path());
    }
    for (const auto& [name, code] : expected()) {
        EXPECT_TRUE(seeds.contains(name)) << name << " is missing: run make_gguf_seeds.py";
    }
    for (const auto& [name, path] : seeds) {
        const auto want = expected().find(name);
        ASSERT_NE(want, expected().end()) << name << " has no expected error class";
        const std::vector<std::byte> file = read_file(path);
        const auto cpp = ulie::loader::detail::parse_gguf_cpp(file);
        const auto rust = ulie::loader::detail::parse_gguf_rust(file);
        EXPECT_EQ(cpp.status().code(), want->second) << name << ": " << cpp.status().to_string();
        EXPECT_EQ(ulie::loader::testing::parser_difference(cpp, rust), "") << name;
    }
}

}  // namespace
