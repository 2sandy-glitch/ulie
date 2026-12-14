// SPDX-License-Identifier: Apache-2.0
// request_json_fuzz.cpp: libFuzzer target for the request body parsers of /v1/chat/completions
// and /v1/completions, the input that comes straight from the network.

#include <cstddef>
#include <cstdint>

#include <nlohmann/json.hpp>

#include "server/openai/request_types.h"

// The body goes through the same steps as in the server: JSON parse without exceptions, then each
// endpoint's parser. Any body must give a request or an ApiError. An accepted completion request
// must hold only token ids below the vocabulary, as the parser promises.
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    const auto body = nlohmann::json::parse(data, data + size, nullptr, /*allow_exceptions=*/false);
    if (body.is_discarded()) {
        return 0;
    }
    ulie::server::RequestLimits limits;
    limits.vocab_size = 1000;
    limits.max_messages = 64;

    ulie::server::ChatRequest chat;
    (void)ulie::server::parse_chat_request(body, limits, chat);

    ulie::server::CompletionRequest completion;
    if (!ulie::server::parse_completion_request(body, limits, completion).has_value()) {
        for (const auto id : completion.prompt_ids) {
            if (id < 0 || id >= limits.vocab_size) {
                __builtin_trap();
            }
        }
    }
    return 0;
}
