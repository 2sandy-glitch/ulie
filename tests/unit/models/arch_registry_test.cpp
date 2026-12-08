// SPDX-License-Identifier: Apache-2.0
// arch_registry_test.cpp: each registry entry, planned entries and unknown names.

#include <string>
#include <string_view>

#include <gtest/gtest.h>

#include "ulie/model_config.h"
#include "ulie/model_registry.h"
#include "ulie/status.h"

namespace {

using ulie::ErrorCode;
using ulie::models::ArchFamily;
using ulie::models::ArchStatus;
using ulie::models::AttentionBiasRule;
using ulie::models::find_architecture;

TEST(ArchRegistry, SupportedEntries) {
    const auto qwen3 = find_architecture("Qwen3ForCausalLM");
    ASSERT_TRUE(qwen3.ok()) << qwen3.status().to_string();
    EXPECT_EQ((*qwen3)->family, ArchFamily::kLlamaLayout);
    EXPECT_TRUE((*qwen3)->qk_norm);
    EXPECT_EQ((*qwen3)->bias_rule, AttentionBiasRule::kFromConfig);

    const auto qwen2 = find_architecture("Qwen2ForCausalLM");
    ASSERT_TRUE(qwen2.ok()) << qwen2.status().to_string();
    EXPECT_FALSE((*qwen2)->qk_norm);
    EXPECT_EQ((*qwen2)->bias_rule, AttentionBiasRule::kAlwaysQkv);

    const auto llama = find_architecture("LlamaForCausalLM");
    ASSERT_TRUE(llama.ok()) << llama.status().to_string();
    EXPECT_FALSE((*llama)->qk_norm);
    EXPECT_EQ((*llama)->bias_rule, AttentionBiasRule::kFromConfig);

    for (const auto* e : {*qwen3, *qwen2, *llama}) {
        EXPECT_EQ(e->status, ArchStatus::kSupported);
        EXPECT_FALSE(e->weight_names.empty());
        EXPECT_FALSE(e->options.empty());
    }
}

TEST(ArchRegistry, MistralIsPlannedForV02) {
    const auto r = find_architecture("MistralForCausalLM");
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kUnsupported);
    EXPECT_NE(r.status().message().find("planned for v0.2"), std::string_view::npos)
        << r.status().to_string();
}

TEST(ArchRegistry, UnknownNamesTheArchitectureAndListsSupported) {
    for (const char* name : {"GPT2LMHeadModel", "qwen3forcausallm", "", "Qwen3ForCausalLM "}) {
        SCOPED_TRACE(name);
        const auto r = find_architecture(name);
        ASSERT_FALSE(r.ok());
        EXPECT_EQ(r.status().code(), ErrorCode::kUnsupported);
        const ulie::Status status = r.status();  // message() views into this Status
        const std::string_view msg = status.message();
        EXPECT_NE(msg.find(std::string("\"") + name + "\""), std::string_view::npos) << msg;
        EXPECT_NE(msg.find("Qwen3ForCausalLM, Qwen2ForCausalLM, LlamaForCausalLM"),
                  std::string_view::npos)
            << msg;
    }
}

TEST(ArchRegistry, SupportedListExcludesPlanned) {
    EXPECT_EQ(ulie::models::supported_architectures(),
              "Qwen3ForCausalLM, Qwen2ForCausalLM, LlamaForCausalLM");
    bool saw_mistral = false;
    for (const auto& e : ulie::models::architecture_entries()) {
        if (e.architecture == "MistralForCausalLM") {
            saw_mistral = true;
            EXPECT_EQ(e.status, ArchStatus::kPlanned);
            EXPECT_EQ(e.planned_version, "v0.2");
        }
    }
    EXPECT_TRUE(saw_mistral);
}

}  // namespace
