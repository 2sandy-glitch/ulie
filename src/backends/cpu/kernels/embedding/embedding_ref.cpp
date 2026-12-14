// SPDX-License-Identifier: Apache-2.0
// embedding_ref.cpp: token embedding lookup (gather rows). Memory-bound copy; no SIMD variant.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "backends/cpu/cpu_kernels.h"
#include "ulie/check.h"
#include "ulie/status.h"

namespace ulie::cpu {

Status embedding_ref(const float* table, size_t vocab, size_t dim, const int32_t* ids, size_t n_ids,
                     float* out) {
    ULIE_CHECK(n_ids == 0 || (ids != nullptr && (dim == 0 || out != nullptr)),
               "embedding: null ids or out");
    ULIE_CHECK(vocab == 0 || dim == 0 || table != nullptr, "embedding: null table");
    for (size_t t = 0; t < n_ids; ++t) {
        const int32_t id = ids[t];
        if (std::cmp_less(id, 0) || std::cmp_greater_equal(id, vocab)) {
            return Status::out_of_range("embedding: token id " + std::to_string(id) + " at index " +
                                        std::to_string(t) + " is outside the vocabulary of " +
                                        std::to_string(vocab));
        }
        const float* row = table + (static_cast<size_t>(id) * dim);
        std::copy(row, row + dim, out + (t * dim));
    }
    return {};
}

}  // namespace ulie::cpu
