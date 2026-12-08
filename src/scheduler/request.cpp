// SPDX-License-Identifier: Apache-2.0
// request.cpp: request state names.

#include "scheduler/request.h"

namespace ulie::scheduler {

std::string_view request_state_name(RequestState s) noexcept {
    switch (s) {
        case RequestState::kWaiting:
            return "waiting";
        case RequestState::kRunning:
            return "running";
        case RequestState::kPreempted:
            return "preempted";
        case RequestState::kFinished:
            return "finished";
    }
    return "unknown";
}

}  // namespace ulie::scheduler
