// SPDX-License-Identifier: Apache-2.0
// gguf_types.cpp: the ggml tensor types ULIE knows: name, elements per block, bytes per block.

#include <cstdint>
#include <string_view>

#include "ulie/gguf.h"

namespace ulie::loader {

namespace {

struct TypeEntry {
    uint32_t id;
    std::string_view name;
    GgmlBlock block;
};

// Block layouts from ggml (ggml-common.h): QK = elements per block, then the block struct size.
constexpr TypeEntry kTypes[] = {
    {0, "F32", {1, 4}},       {1, "F16", {1, 2}},       {2, "Q4_0", {32, 18}},
    {3, "Q4_1", {32, 20}},    {6, "Q5_0", {32, 22}},    {7, "Q5_1", {32, 24}},
    {8, "Q8_0", {32, 34}},    {9, "Q8_1", {32, 36}},    {10, "Q2_K", {256, 84}},
    {11, "Q3_K", {256, 110}}, {12, "Q4_K", {256, 144}}, {13, "Q5_K", {256, 176}},
    {14, "Q6_K", {256, 210}}, {15, "Q8_K", {256, 292}}, {24, "I8", {1, 1}},
    {25, "I16", {1, 2}},      {26, "I32", {1, 4}},      {27, "I64", {1, 8}},
    {28, "F64", {1, 8}},      {30, "BF16", {1, 2}},
};

const TypeEntry* type_entry(uint32_t id) {
    for (const TypeEntry& e : kTypes) {
        if (e.id == id) {
            return &e;
        }
    }
    return nullptr;
}

}  // namespace

GgmlBlock ggml_block(uint32_t type_id) noexcept {
    const TypeEntry* e = type_entry(type_id);
    return e != nullptr ? e->block : GgmlBlock{};
}

std::string_view ggml_type_name(uint32_t type_id) noexcept {
    const TypeEntry* e = type_entry(type_id);
    return e != nullptr ? e->name : std::string_view("unknown");
}

}  // namespace ulie::loader
