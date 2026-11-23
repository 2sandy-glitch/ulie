# Domain 2: Model architecture compatibility

**Priority:** Critical · **Status:** ⬜ not started · **Feeds PRD sections:** Model support; Architecture (model registry)

Scope as given: [brief.md, domain 2](../brief.md). This note holds the analysis.

## Questions to answer
- What differs between the families in the brief (dense, MoE, multimodal, reasoning, encoder-decoder, Mamba, hybrid) at the layer level
- Attention variants: MHA, MQA, GQA, MLA, sliding window; what each needs from the KV cache and kernels
- RoPE variants (scaling methods, partial rotary) and how configs express them
- Norms and activations across families; MoE routing and shared experts
- What a model architecture registry looks like in vLLM, SGLang and llama.cpp; what our standard execution interface should be
- Which families are in v1, which later, which out of scope; justify by usage and effort

## Sources to start from
- Hugging Face model configs and modeling code for Llama, Qwen2.5/Qwen3, Mistral, Mixtral, DeepSeek-V3, T5, Mamba
- vLLM model_executor/models; llama.cpp model architecture table
- Papers: GQA, MQA, DeepSeek-V2 (MLA), Mamba, Mixtral

## Findings
_(to write: facts with links, versions and dates; mark anything not verified)_

## Options
_(to write: each option with its trade-offs: effort, performance, portability, learning value)_

## Recommendation
_(to write: the choice, and why)_

## Impact on the PRD
_(to write: requirements to add, change or drop; risks; open questions)_
