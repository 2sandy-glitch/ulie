// SPDX-License-Identifier: Apache-2.0
// gguf_model.h: map a llama.cpp GGUF file onto ULIE's model config and Hugging Face tensor names
// (T44). Internal to the models modules; include as "models/gguf_model.h".
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ulie/gguf.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models {

// The normalised config of a GGUF model. The GGUF metadata is turned into the config.json a
// Hugging Face checkpoint of the same model would carry, then parsed by parse_model_config, so a
// GGUF model passes the same checks and caps as a safetensors one.
//
// Supported: GGUF version 3, one file, general.architecture "qwen3" with the ten keys that describe
// it. The rest is kUnsupported and named: "llama" GGUF files store the q and k projections permuted
// for llama.cpp's RoPE, which ULIE does not undo yet; an unknown "qwen3.*" key can change the
// maths. Missing or mistyped keys are kInvalidArgument naming the key. tie_word_embeddings is true
// when the file has no output.weight; vocab_size is the first dim of token_embd.weight;
// eos_token_ids holds the file's eos, eot and eom ids.
Result<ModelConfig> gguf_model_config(const loader::GgufFile& file);

// How many tensors of each type `file` has, in the order of the type ids: {"F32", 113}, ...
std::vector<std::pair<std::string, int64_t>> count_tensor_types(const loader::GgufFile& file);

// The GGUF tensor name of a Hugging Face Llama-layout tensor name, e.g.
// "model.layers.3.self_attn.q_proj.weight" -> "blk.3.attn_q.weight". Empty when there is none.
std::string gguf_tensor_name(std::string_view hf_name);

}  // namespace ulie::models
