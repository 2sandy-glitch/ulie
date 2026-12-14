// SPDX-License-Identifier: Apache-2.0
// csr_page_table.cpp: CSR int32 page-table export with overflow checks.

#include "kv_cache/page_table/csr_page_table.h"

#include <limits>
#include <string>
#include <utility>

namespace ulie::kv {

namespace detail {

Result<int32_t> csr_advance(int32_t offset, size_t count) {
    constexpr auto kMax = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (offset < 0 || count > kMax - static_cast<size_t>(offset)) {
        return Status::out_of_range("CSR page table: " + std::to_string(offset) + " + " +
                                    std::to_string(count) + " block ids do not fit in int32");
    }
    return static_cast<int32_t>(static_cast<size_t>(offset) + count);
}

}  // namespace detail

Result<CsrPageTable> build_csr(std::span<const BlockTable* const> tables, int32_t block_size) {
    if (block_size <= 0) {
        return Status::invalid_argument("build_csr: block_size must be positive");
    }
    if (tables.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return Status::out_of_range("build_csr: batch too large for int32");
    }
    CsrPageTable csr;
    csr.indptr.reserve(tables.size() + 1);
    csr.last_page_len.reserve(tables.size());
    csr.indptr.push_back(0);
    for (const BlockTable* t : tables) {
        if (t == nullptr) {
            return Status::invalid_argument("build_csr: null table");
        }
        const int64_t tokens = t->num_tokens();
        const int64_t want = (tokens / block_size) + (tokens % block_size != 0 ? 1 : 0);
        if (std::cmp_not_equal(want, t->blocks().size())) {
            return Status::internal("build_csr: table has " + std::to_string(t->blocks().size()) +
                                    " blocks for " + std::to_string(tokens) + " tokens");
        }
        ULIE_ASSIGN_OR_RETURN(const int32_t end,
                              detail::csr_advance(csr.indptr.back(), t->blocks().size()));
        csr.indices.insert(csr.indices.end(), t->blocks().begin(), t->blocks().end());
        csr.indptr.push_back(end);
        csr.last_page_len.push_back(
            tokens == 0 ? 0 : static_cast<int32_t>(((tokens - 1) % block_size) + 1));
    }
    return csr;
}

}  // namespace ulie::kv
