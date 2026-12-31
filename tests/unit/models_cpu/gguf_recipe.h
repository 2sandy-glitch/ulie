// SPDX-License-Identifier: Apache-2.0
// gguf_recipe.h: a GGUF model file made from a few bytes, and its whole way through the load of a
// CPU model (RFC-0009). Shared by gguf_model_fuzz (libFuzzer) and gguf_recipe_test.cpp.
//
// The bytes are a recipe, not a file: each one says how one key, list or tensor of a small valid
// Qwen3 file changes. 0, or no byte left, changes nothing. So most files get past the parser, which
// has a target of its own (gguf_fuzz), and reach the checks behind it.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "backends/cpu/cpu_kernels.h"
#include "gguf_test_util.h"
#include "models/cpu/contiguous_kv_cache.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/cpu/weight_store.h"
#include "models/gguf_text.h"
#include "ulie/gguf.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::cpu::testing {

class RecipeBytes {
public:
    explicit RecipeBytes(std::span<const uint8_t> bytes) : bytes_(bytes) {}

    uint8_t next() {
        if (bytes_.empty()) {
            return 0;
        }
        const uint8_t b = bytes_.front();
        bytes_ = bytes_.subspan(1);
        return b;
    }

    uint64_t next_u64() {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v = (v << 8U) | next();
        }
        return v;
    }

    std::string next_text() {
        std::string text(next() % 12, ' ');
        for (char& c : text) {
            c = static_cast<char>(next());
        }
        return text;
    }

private:
    std::span<const uint8_t> bytes_;
};

// The files of one recipe.
struct RecipeModel {
    using Builder = loader::testing::GgufBuilder;

    static constexpr uint32_t kVocab = 8;  // ids 0-5 have a token, 6 and 7 pad the list
    static constexpr uint32_t kHidden = 32;
    static constexpr uint32_t kHeadDim = 16;
    static constexpr int32_t kEnd = 5;

    Builder gguf;
    std::vector<std::optional<std::string>> tokenizer;  // tokenizer.json: the text of each id
    std::string generation_config;                      // empty: no such file

    explicit RecipeModel(std::span<const uint8_t> recipe) {
        RecipeBytes in(recipe);
        gguf.version = in.next() == 1 ? 2 : 3;
        add_architecture(in);
        add_tokens(in);
        add_extra_keys(in);
        add_tensors(in);
        add_text_folder(in);
    }

private:
    // One unsigned key: as it should be, missing, of another type, or another number.
    void number(RecipeBytes& in, const std::string& key, uint32_t valid) {
        const std::array<uint64_t, 6> others = {0,         uint64_t{valid} + 1, uint64_t{valid} * 2,
                                                1U << 31U, INT64_MAX,           UINT64_MAX};
        const std::size_t change = in.next();
        if (change == 0 || change > 5 + others.size()) {
            gguf.kv_u32(key, valid);
        } else if (change == 2) {
            gguf.kv_string(key, "4");
        } else if (change == 3) {
            gguf.kv_f32(key, static_cast<float>(valid));
        } else if (change == 4) {
            gguf.kv_i32(key, -1);
        } else if (change == 5) {
            gguf.kv_u64(key, in.next_u64());
        } else if (change > 5) {
            gguf.kv_u64(key, others.at(change - 6));
        }
    }

    void real(RecipeBytes& in, const std::string& key, float valid) {
        const uint8_t change = in.next();
        if (change == 0 || change > 5) {
            gguf.kv_f32(key, valid);
        } else if (change == 2) {
            gguf.kv_string(key, "1");
        } else if (change == 3) {
            gguf.kv_u32(key, 1);
        } else if (change == 4) {
            gguf.kv(key, 12, Builder::enc(in.next_u64()));  // any float64
        } else if (change == 5) {
            gguf.kv_f32(key, 0.0F);
        }
    }

    void add_architecture(RecipeBytes& in) {
        const uint8_t change = in.next();
        if (change != 1) {
            gguf.kv_string("general.architecture", change == 2   ? in.next_text()
                                                   : change == 3 ? "llama"
                                                                 : "qwen3");
        }
        number(in, "qwen3.block_count", 1);
        number(in, "qwen3.context_length", 64);
        number(in, "qwen3.embedding_length", kHidden);
        number(in, "qwen3.feed_forward_length", kHidden);
        number(in, "qwen3.attention.head_count", 2);
        number(in, "qwen3.attention.head_count_kv", 1);
        number(in, "qwen3.attention.key_length", kHeadDim);
        number(in, "qwen3.attention.value_length", kHeadDim);
        real(in, "qwen3.attention.layer_norm_rms_epsilon", 1e-6F);
        real(in, "qwen3.rope.freq_base", 1000000.0F);
    }

    void add_tokens(RecipeBytes& in) {
        std::vector<std::string> tokens = {"a", "b", "c", "d", "e", "<end>", "[PAD6]", "[PAD7]"};
        std::vector<int32_t> types = {1, 1, 1, 1, 1, 3, 5, 5};
        tokenizer.assign(tokens.begin(), tokens.begin() + kEnd + 1);

        const uint8_t change = in.next();
        if (change == 1) {
            tokens.push_back(in.next_text());
        } else if (change == 2) {
            tokens.resize(in.next() % kVocab);
        } else if (change == 3) {
            const std::size_t id = in.next() % kVocab;
            tokens[id] = in.next_text();
        }
        if (change == 4) {
            gguf.kv_i32s("tokenizer.ggml.tokens", types);
        } else if (change != 5) {
            gguf.kv_strings("tokenizer.ggml.tokens", tokens);
        }

        const uint8_t type_change = in.next();
        if (type_change == 1) {
            types.push_back(1);
        } else if (type_change == 2) {
            const std::size_t id = in.next() % kVocab;
            types[id] = in.next() % 8;
        }
        if (type_change == 3) {
            gguf.kv_strings("tokenizer.ggml.token_type", tokens);
        } else if (type_change != 4) {
            gguf.kv_i32s("tokenizer.ggml.token_type", types);
        }

        number(in, "tokenizer.ggml.eos_token_id", kEnd);
        for (const char* name : {"eot", "eom", "bos", "padding"}) {  // the valid file has none
            if (in.next() == 1) {
                number(in, std::string("tokenizer.ggml.") + name + "_token_id", kEnd);
            }
        }

        const uint8_t in_folder = in.next();  // what tokenizer.json says
        if (in_folder == 1) {
            tokenizer.emplace_back("[PAD6]");
        } else if (in_folder == 2) {
            tokenizer.pop_back();
        } else if (in_folder == 3) {
            tokenizer[in.next() % tokenizer.size()].reset();
        } else if (in_folder == 4) {
            tokenizer.resize(kVocab + 2, "z");
        }
    }

    void add_extra_keys(RecipeBytes& in) {
        constexpr std::array<std::string_view, 4> kStarts = {"qwen3.", "qwen3", "general.", ""};
        const uint8_t keys = in.next();
        for (uint8_t i = 0; i < keys && keys < 4; ++i) {
            std::string key(kStarts.at(in.next() % kStarts.size()));
            key += in.next_text();
            gguf.kv_u32(key, in.next());
        }
        if (in.next() == 1) {
            number(in, "split.count", 1);
        }
    }

    // One tensor: its GGUF name and dims, innermost first; missing, or with another name, type or
    // shape.
    void tensor(RecipeBytes& in, std::string name, std::vector<uint64_t> ne) {
        uint32_t type = 0;  // F32
        const uint8_t change = in.next();
        if (change == 1) {
            return;
        }
        if (change == 2) {
            ne.front() = in.next();
        } else if (change == 3) {
            ne.back() = in.next();
        } else if (change == 4) {
            ne.push_back(1);
        } else if (change == 5) {
            ne.insert(ne.begin(), 1);
        } else if (change == 6) {
            name = in.next_text();
        } else if (change == 7) {
            type = in.next() % 40;
        } else if (change == 8) {
            type = 8;  // Q8_0
        }
        const loader::GgmlBlock block = loader::ggml_block(type);
        uint64_t bytes = 0;
        if (block.elements != 0) {
            bytes = block.bytes;
            for (const uint64_t d : ne) {
                bytes *= d;
            }
            bytes /= block.elements;
        }
        gguf.tensor({.name = std::move(name), .ne = std::move(ne), .type = type, .nbytes = bytes});
    }

    void add_tensors(RecipeBytes& in) {
        constexpr uint64_t h = kHidden;
        constexpr uint64_t q = uint64_t{2} * kHeadDim;
        constexpr uint64_t kv = kHeadDim;
        tensor(in, "token_embd.weight", {h, kVocab});
        tensor(in, "blk.0.attn_norm.weight", {h});
        tensor(in, "blk.0.attn_q.weight", {h, q});
        tensor(in, "blk.0.attn_k.weight", {h, kv});
        tensor(in, "blk.0.attn_v.weight", {h, kv});
        tensor(in, "blk.0.attn_output.weight", {q, h});
        tensor(in, "blk.0.attn_q_norm.weight", {kHeadDim});
        tensor(in, "blk.0.attn_k_norm.weight", {kHeadDim});
        tensor(in, "blk.0.ffn_norm.weight", {h});
        tensor(in, "blk.0.ffn_gate.weight", {h, h});
        tensor(in, "blk.0.ffn_up.weight", {h, h});
        tensor(in, "blk.0.ffn_down.weight", {h, h});
        tensor(in, "output_norm.weight", {h});
        const uint8_t more = in.next();
        if (more == 1) {  // an LM head of its own
            tensor(in, "output.weight", {h, kVocab});
        } else if (more == 2) {
            tensor(in, "blk.0.attn_q.bias", {q});
            tensor(in, "blk.0.attn_k.bias", {kv});
            tensor(in, "blk.0.attn_v.bias", {kv});
        } else if (more == 3) {
            tensor(in, in.next_text(), {h});
        }
    }

    void add_text_folder(RecipeBytes& in) {
        const uint8_t change = in.next();
        if (change == 1) {
            return;
        }
        generation_config =
            change == 2 ? R"({"temperature": 0.7})"
            : change == 3
                ? R"({"eos_token_id": )" + std::to_string(static_cast<int64_t>(in.next_u64())) + "}"
                : R"({"eos_token_id": 5})";
    }
};

// How far a file got: the check that refused it, or kRan when it gave logits.
enum class RecipeEnd : uint8_t { kFile, kTokens, kStopIds, kWeights, kRan };

struct RecipeResult {
    RecipeEnd end = RecipeEnd::kFile;
    std::string broken;  // the rule that the load broke; empty when all of them hold
};

// Writes the files of `recipe` into `dir` and loads them in the order of the ulie commands. After
// each step it checks what the next one relies on.
inline RecipeResult run_recipe(std::span<const uint8_t> recipe, const std::filesystem::path& dir) {
    RecipeModel model(recipe);
    const auto write = [](const std::filesystem::path& path, const char* data, std::size_t size) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(data, static_cast<std::streamsize>(size));
    };
    const auto bytes = model.gguf.build();
    write(dir / "recipe.gguf", reinterpret_cast<const char*>(bytes.data()), bytes.size());
    if (model.generation_config.empty()) {
        std::filesystem::remove(dir / "generation_config.json");
    } else {
        write(dir / "generation_config.json", model.generation_config.data(),
              model.generation_config.size());
    }

    // A refusal is a good end when its message holds only printable ASCII.
    const auto refused = [](RecipeEnd end, const Status& s) {
        const bool clean = !s.message().empty() && std::ranges::all_of(s.message(), [](char c) {
            return static_cast<unsigned char>(c) >= 0x20U && static_cast<unsigned char>(c) <= 0x7EU;
        });
        return RecipeResult{.end = end, .broken = clean ? "" : "a message with raw bytes"};
    };

    Result<OpenGguf> open = open_gguf_model(dir / "recipe.gguf");
    if (!open.ok()) {
        return refused(RecipeEnd::kFile, open.status());
    }
    ModelConfig& config = open->config;
    const loader::GgufTensorInfo* embed = open->file->find("token_embd.weight");
    if (embed == nullptr || embed->shape.empty() || config.vocab_size != embed->shape[0] ||
        config.hidden_size <= 0 || config.num_attention_heads <= 0 ||
        config.num_key_value_heads <= 0 ||
        config.num_attention_heads % config.num_key_value_heads != 0) {
        return {.end = RecipeEnd::kFile, .broken = "an accepted config that cannot be used"};
    }

    const auto& tokenizer = model.tokenizer;
    const auto text_of = [&tokenizer](int32_t id) -> std::optional<std::string> {
        const auto i = static_cast<std::size_t>(id);
        return id >= 0 && i < tokenizer.size() ? tokenizer[i] : std::nullopt;
    };
    const auto known =
        std::ranges::count_if(tokenizer, [](const auto& t) { return t.has_value(); });
    if (Status s =
            check_token_list(*open->file, config.vocab_size, static_cast<int32_t>(known), text_of);
        !s.ok()) {
        return refused(RecipeEnd::kTokens, s);
    }
    const auto& tokens =
        std::get<std::vector<std::string>>(*open->file->find_value("tokenizer.ggml.tokens"));
    for (std::size_t i = 0; i < tokenizer.size(); ++i) {
        if (tokenizer[i].has_value() && (i >= tokens.size() || tokens[i] != *tokenizer[i])) {
            return {.end = RecipeEnd::kTokens, .broken = "accepted token lists that differ"};
        }
    }

    if (const Result<StopIds> stop = read_stop_ids(*open->file, dir, config); !stop.ok()) {
        return refused(RecipeEnd::kStopIds, stop.status());
    }
    for (const int64_t id : config.stop_token_ids()) {
        if (id < 0 || id >= config.vocab_size) {
            return {.end = RecipeEnd::kStopIds, .broken = "a stop id outside the vocabulary"};
        }
    }

    const uint64_t counted = f32_weight_bytes(config);  // what the memory check goes by
    const auto vocab = static_cast<std::size_t>(config.vocab_size);
    const Result<LlamaCpuModel> loaded =
        LlamaCpuModel::load_gguf(*open->file, config, nullptr, ulie::cpu::cpu_kernels());
    if (!loaded.ok()) {
        return refused(RecipeEnd::kWeights, loaded.status());
    }
    if (loaded->weights().bytes() > counted) {
        return {.end = RecipeEnd::kWeights, .broken = "more weights than the memory check counted"};
    }
    ContiguousKvCache cache = loaded->new_cache(2);
    std::vector<float> logits(vocab);
    const std::array<int32_t, 2> ids = {0, static_cast<int32_t>(vocab - 1)};
    const Status step = loaded->forward(ids, cache, logits);
    return {.end = RecipeEnd::kRan, .broken = step.ok() ? "" : "no step after a good load"};
}

}  // namespace ulie::models::cpu::testing
