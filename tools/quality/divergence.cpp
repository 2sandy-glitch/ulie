// SPDX-License-Identifier: Apache-2.0
// Not written yet: the tests come first (T50).
#include "divergence.h"

namespace ulie::quality {

Status log_softmax(std::span<const float>, std::span<float>) {
    return {};
}

RowFacts row_facts(std::span<const float>, std::span<const float>, int32_t) {
    return {};
}

HeadRow keep_head(std::span<const float>, double) {
    return {};
}

double kl_divergence(const HeadRow&, std::span<const float>) {
    return -1.0;
}

}  // namespace ulie::quality
