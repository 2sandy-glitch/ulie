// SPDX-License-Identifier: Apache-2.0
// kv_cache/blocks/block_table_diff.h: staged block-table changes (D28) and their replay.
#pragma once

#include <cstdint>
#include <map>
#include <span>
#include <vector>

#include "kv_cache/kv_types.h"
#include "ulie/status.h"

// D28: block-table updates are staged as diffs. KvManager records every change to every table in
// order; once per step the engine takes the list and applies it to its device page tables in one
// go, instead of re-uploading whole tables. apply_diffs() is the host-side reference of that
// replay, used by the tests to show the diff stream rebuilds exactly the manager's tables.

namespace ulie::kv {

enum class DiffOp : uint8_t {
    kCreate,   // a new, empty table for `request`
    kAppend,   // push `block` at position `index` (index == current length)
    kReplace,  // table[index] = block (copy-on-write swapped the block)
    kDrop,     // the request's table is gone (its blocks were released)
};

struct BlockTableDiff {
    DiffOp op = DiffOp::kCreate;
    RequestId request = 0;
    int32_t index = -1;
    BlockId block = kNullBlock;

    friend bool operator==(const BlockTableDiff&, const BlockTableDiff&) = default;
};

// Request id to its block ids, ordered by id so two mirrors compare with ==.
using PageTableMirror = std::map<RequestId, std::vector<BlockId>>;

// Applies `diffs` in order. A diff that does not fit the mirror (create of an existing request,
// append at the wrong index, replace out of range, drop of an unknown request) is kInternal and
// stops the replay there.
Status apply_diffs(std::span<const BlockTableDiff> diffs, PageTableMirror& mirror);

}  // namespace ulie::kv
