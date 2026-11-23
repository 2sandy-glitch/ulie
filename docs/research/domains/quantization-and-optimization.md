# Domain 7: Quantization and model optimization

**Priority:** High · **Status:** ⬜ not started · **Feeds PRD sections:** Functional (precision); Model support; Non-functional

Scope as given: [brief.md, domain 7](../brief.md). This note holds the analysis.

## Questions to answer
- Which precisions in v1 (FP16/BF16 certainly; FP8, INT8, INT4?) per GPU generation
- Weight-only (GPTQ, AWQ) vs weight+activation (SmoothQuant); which pre-quantized checkpoints to accept
- GGUF quant types: read them or not
- KV cache quantization (links to domain 5)
- Kernel fusion, FlashAttention, CUDA/HIP graphs: expected gains and effort
- How to validate quality after quantization (perplexity, task accuracy)

## Sources to start from
- GPTQ, AWQ, SmoothQuant, FlashAttention 1/2/3 papers
- TensorRT-LLM and vLLM quantization support matrices

## Findings
_(to write: facts with links, versions and dates; mark anything not verified)_

## Options
_(to write: each option with its trade-offs: effort, performance, portability, learning value)_

## Recommendation
_(to write: the choice, and why)_

## Impact on the PRD
_(to write: requirements to add, change or drop; risks; open questions)_
