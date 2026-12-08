// SPDX-License-Identifier: Apache-2.0
// state_rows.cpp: the fixed per-request state rows of the engine loop (T15).

#include "engine/state_rows.h"

#include <cstddef>
#include <cstdint>
#include <string>

#include "ulie/status.h"

namespace ulie::engine {

RowTable::RowTable(std::size_t capacity) : rows_(capacity) {
    free_.reserve(capacity);
    for (std::size_t i = capacity; i > 0; --i) {
        free_.push_back(static_cast<int32_t>(i - 1));
    }
}

Result<int32_t> RowTable::acquire(RequestId request) {
    if (index_.contains(request)) {
        return Status::already_exists("engine: request " + std::to_string(request) +
                                      " already holds a state row");
    }
    if (free_.empty()) {
        return Status::resource_exhausted("engine: every state row is in use");
    }
    const int32_t row = free_.back();
    free_.pop_back();
    RowState& r = at(row);
    r = RowState{};
    r.request = request;
    r.in_use = true;
    index_.emplace(request, row);
    return row;
}

Status RowTable::release(RequestId request) {
    const auto it = index_.find(request);
    if (it == index_.end()) {
        return Status::not_found("engine: request " + std::to_string(request) +
                                 " holds no state row");
    }
    const int32_t row = it->second;
    at(row) = RowState{};
    free_.push_back(row);
    index_.erase(it);
    return {};
}

int32_t RowTable::find(RequestId request) const {
    const auto it = index_.find(request);
    return it == index_.end() ? -1 : it->second;
}

Status RowTable::check_invariants() const {
    if (index_.size() + free_.size() != rows_.size()) {
        return Status::internal("engine rows: in use + free != capacity");
    }
    std::size_t used = 0;
    for (std::size_t i = 0; i < rows_.size(); ++i) {
        const RowState& r = rows_[i];
        if (!r.in_use) {
            continue;
        }
        ++used;
        const auto it = index_.find(r.request);
        if (it == index_.end() || it->second != static_cast<int32_t>(i)) {
            return Status::internal("engine rows: row " + std::to_string(i) +
                                    " is in use but not indexed under its request");
        }
    }
    if (used != index_.size()) {
        return Status::internal("engine rows: indexed rows != rows in use");
    }
    return {};
}

}  // namespace ulie::engine
