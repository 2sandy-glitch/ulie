// SPDX-License-Identifier: Apache-2.0
// kv_cache/page_table/csr_page_table.h: CSR int32 export of block tables for a batch (FR-K09).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "kv_cache/blocks/block_table.h"
#include "ulie/status.h"

// The layout our kernels and FlashInfer both read (ADR-0016):
//   indptr[i]..indptr[i+1]   the slice of `indices` holding request i's block ids, in order
//   indices                  block ids
//   last_page_len[i]         tokens in request i's last block, 1..block_size (0 if it has none)
// Everything is int32; sizes that do not fit are kOutOfRange, never a wrapped value.

namespace ulie::kv {

struct CsrPageTable {
    std::vector<int32_t> indptr;
    std::vector<int32_t> indices;
    std::vector<int32_t> last_page_len;
};

// tables[i] is request i of the batch; none may be null. kInternal when a table's block count
// does not match its token count.
Result<CsrPageTable> build_csr(std::span<const BlockTable* const> tables, int32_t block_size);

namespace detail {
// offset + count as int32, or kOutOfRange. Exposed for the overflow test.
Result<int32_t> csr_advance(int32_t offset, size_t count);
}  // namespace detail

}  // namespace ulie::kv
