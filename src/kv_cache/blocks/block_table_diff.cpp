// SPDX-License-Identifier: Apache-2.0
// block_table_diff.cpp: replay of staged block-table diffs.

#include "kv_cache/blocks/block_table_diff.h"

#include <cstddef>
#include <string>

namespace ulie::kv {

Status apply_diffs(std::span<const BlockTableDiff> diffs, PageTableMirror& mirror) {
    for (const BlockTableDiff& d : diffs) {
        const std::string who = "request " + std::to_string(d.request);
        if (d.op == DiffOp::kCreate) {
            if (!mirror.emplace(d.request, std::vector<BlockId>{}).second) {
                return Status::internal("diff: create of existing " + who);
            }
            continue;
        }
        const auto it = mirror.find(d.request);
        if (it == mirror.end()) {
            return Status::internal("diff: unknown " + who);
        }
        std::vector<BlockId>& table = it->second;
        switch (d.op) {
            case DiffOp::kAppend:
                if (d.index < 0 || static_cast<size_t>(d.index) != table.size()) {
                    return Status::internal("diff: append at the wrong index for " + who);
                }
                table.push_back(d.block);
                break;
            case DiffOp::kReplace:
                if (d.index < 0 || static_cast<size_t>(d.index) >= table.size()) {
                    return Status::internal("diff: replace out of range for " + who);
                }
                table[static_cast<size_t>(d.index)] = d.block;
                break;
            case DiffOp::kDrop:
                mirror.erase(it);
                break;
            case DiffOp::kCreate:
                break;  // handled above
        }
    }
    return {};
}

}  // namespace ulie::kv
