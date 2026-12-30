// SPDX-License-Identifier: Apache-2.0
// gguf_text.cpp: check_token_list and read_stop_ids.

#include "gguf_text.h"

#include <cstdint>
#include <filesystem>

#include "ulie/gguf.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models {

Status check_token_list(const loader::GgufFile& /*file*/, int64_t /*vocab_size*/,
                        int32_t /*tokenizer_size*/, const TokenText& /*text_of*/) {
    return {};
}

Result<StopIds> read_stop_ids(const loader::GgufFile& /*file*/,
                              const std::filesystem::path& /*text_dir*/, ModelConfig& /*config*/) {
    return StopIds{.source = "none", .missing_eos = {}};
}

}  // namespace ulie::models
