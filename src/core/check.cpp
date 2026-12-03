// SPDX-License-Identifier: Apache-2.0
// check.cpp: the failure path of ULIE_CHECK: one error log line, then abort.

#include "ulie/check.h"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

#include "ulie/log.h"

namespace ulie::detail {

void check_failed(std::string_view cond, std::string_view msg, std::string_view file,
                  int line) noexcept {
    // Logger::log never throws; building the message may (std::bad_alloc), so guard it.
    try {
        global_logger().error("core", "check failed: " + std::string(msg),
                              {{"cond", std::string(cond)},
                               {"file", std::string(file)},
                               {"line", static_cast<int64_t>(line)}});
    } catch (...) {
        global_logger().error("core", "check failed");
    }
    std::abort();
}

}  // namespace ulie::detail
