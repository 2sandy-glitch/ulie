// SPDX-License-Identifier: Apache-2.0
// scheduler_config.cpp: SchedulerConfig validation.

#include "scheduler/scheduler_config.h"

#include <string>

namespace ulie::scheduler {

Status validate(const SchedulerConfig& config) {
    if (config.max_num_batched_tokens < 1) {
        return Status::invalid_argument("max_num_batched_tokens must be >= 1, got " +
                                        std::to_string(config.max_num_batched_tokens));
    }
    if (config.max_num_seqs < 1) {
        return Status::invalid_argument("max_num_seqs must be >= 1, got " +
                                        std::to_string(config.max_num_seqs));
    }
    if (config.long_prefill_token_threshold < 0) {
        return Status::invalid_argument(
            "long_prefill_token_threshold must be >= 0 (0 = off), got " +
            std::to_string(config.long_prefill_token_threshold));
    }
    if (config.kv_free_window < 0) {
        return Status::invalid_argument("kv_free_window must be >= 0 (0 = off), got " +
                                        std::to_string(config.kv_free_window));
    }
    if (!config.enable_chunked_prefill && config.long_prefill_token_threshold > 0) {
        return Status::invalid_argument(
            "long_prefill_token_threshold needs enable_chunked_prefill (it caps chunks)");
    }
    return {};
}

}  // namespace ulie::scheduler
