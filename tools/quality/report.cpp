// SPDX-License-Identifier: Apache-2.0
// Not written yet: the tests come first (T50).
#include "report.h"

namespace ulie::quality {

Summary summarize(std::span<const PositionScore>, std::size_t) {
    return {};
}

nlohmann::json to_json(const Summary&) {
    return {};
}

void print_table(const Summary&, std::ostream&) {
}

}  // namespace ulie::quality
