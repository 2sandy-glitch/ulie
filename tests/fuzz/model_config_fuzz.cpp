// SPDX-License-Identifier: Apache-2.0
// model_config_fuzz.cpp: libFuzzer target for the model config readers (config.json and
// generation_config.json text from a model directory).

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "ulie/model_config.h"

// Any input must give a config or an error Status; ASan/UBSan turn memory and arithmetic bugs
// (for example in head-size or RoPE arithmetic) into a crash. An accepted config must have the
// shape the rest of the engine divides by.
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    const std::string_view text(reinterpret_cast<const char*>(data), size);
    const auto config = ulie::models::parse_model_config(text);
    if (config.ok() && (config->num_attention_heads <= 0 || config->num_key_value_heads <= 0 ||
                        config->num_attention_heads % config->num_key_value_heads != 0)) {
        __builtin_trap();
    }
    (void)ulie::models::parse_generation_config(text);
    return 0;
}
