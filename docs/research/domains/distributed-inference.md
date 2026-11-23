# Domain 8: Distributed inference

**Priority:** Medium (design interfaces now, build later) · **Status:** ⬜ not started · **Feeds PRD sections:** Architecture; Roadmap (later phases)

Scope as given: [brief.md, domain 8](../brief.md). This note holds the analysis.

## Questions to answer
- Tensor, pipeline, data, expert and context parallelism: what each splits and costs
- NCCL/RCCL; NVLink vs PCIe; RDMA/InfiniBand
- How a 70B model is split across GPUs in vLLM / TensorRT-LLM
- Which interfaces must exist in v1 so multi-GPU can be added without a rewrite
- Failure handling of distributed workers

## Sources to start from
- Megatron-LM paper (tensor parallelism)
- vLLM distributed docs; NCCL docs

## Findings
_(to write: facts with links, versions and dates; mark anything not verified)_

## Options
_(to write: each option with its trade-offs: effort, performance, portability, learning value)_

## Recommendation
_(to write: the choice, and why)_

## Impact on the PRD
_(to write: requirements to add, change or drop; risks; open questions)_
