// SPDX-License-Identifier: Apache-2.0
// argmax_ref.cpp: greedy pick over one row of logits.

#include <cmath>
#include <cstddef>

#include "backends/cpu/cpu_kernels.h"
#include "ulie/check.h"

namespace ulie::cpu {

size_t argmax_ref(const float* x, size_t n) {
    ULIE_CHECK(n == 0 || x != nullptr, "argmax: null buffer");
    size_t best = n;  // none yet
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(x[i])) {
            continue;
        }
        if (best == n || x[i] > x[best]) {
            best = i;
        }
    }
    return best == n ? 0 : best;
}

}  // namespace ulie::cpu
