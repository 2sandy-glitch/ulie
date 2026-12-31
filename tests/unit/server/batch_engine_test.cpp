// SPDX-License-Identifier: Apache-2.0
// batch_engine_test.cpp: BatchEngine::create when its engine cannot be made, as with a KV cache
// that does not fit in memory: the caller gets the error (`ulie serve` exits 5), not a crash.

#include "server/runners/batch_engine.h"

#include <memory>

#include <gtest/gtest.h>

#include "engine/engine.h"
#include "engine/model_runner.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace {

using ulie::Result;
using ulie::Status;
using ulie::engine::ModelRunner;
using ulie::engine::RowTable;

TEST(BatchEngine, AFailedCreateReturnsItsError) {
    const auto config = ulie::models::parse_model_config(R"({
      "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
      "vocab_size": 256, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
      "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
      "max_position_embeddings": 1024, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
      "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2
    })");
    ASSERT_TRUE(config.ok()) << config.status().to_string();
    ulie::engine::EngineConfig engine;
    engine.num_blocks = 4;
    engine.block_size = 16;
    const auto batch = ulie::server::BatchEngine::create(
        engine, *config,
        [](const RowTable&) -> Result<std::unique_ptr<ModelRunner>> {
            return Status::resource_exhausted("paged KV: out of memory");
        },
        /*log=*/nullptr);
    EXPECT_EQ(batch.status().code(), ulie::ErrorCode::kResourceExhausted)
        << batch.status().to_string();
}

}  // namespace
