# Domain 3: Model formats and loading

**Priority:** High · **Status:** ⬜ not started · **Feeds PRD sections:** Model support; Security; Functional requirements

Scope as given: [brief.md, domain 3](../brief.md). This note holds the analysis.

## Questions to answer
- Safetensors format details; sharded checkpoints and index files
- GGUF format: structure, metadata, quant types; should v1 read it?
- PyTorch checkpoints (pickle): why unsafe; refuse or convert?
- ONNX, TensorRT engines, MLX: read, convert, or out of scope?
- Config parsing and weight-name mapping per architecture
- Lazy and memory-mapped loading; load-time targets
- Tokenizer loading (tokenizer.json, sentencepiece) and chat templates
- Checkpoint validation, remote download (Hugging Face Hub), caching and versioning

## Sources to start from
- safetensors spec; GGUF spec in the ggml repo
- Hugging Face Hub docs
- vLLM and llama.cpp loaders

## Findings
_(to write: facts with links, versions and dates; mark anything not verified)_

## Options
_(to write: each option with its trade-offs: effort, performance, portability, learning value)_

## Recommendation
_(to write: the choice, and why)_

## Impact on the PRD
_(to write: requirements to add, change or drop; risks; open questions)_
