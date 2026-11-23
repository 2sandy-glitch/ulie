# Domain 1: Hardware and accelerator compatibility

**Priority:** Critical · **Status:** ⬜ not started · **Feeds PRD sections:** Backends and compatibility matrix; Architecture; Non-functional

Scope as given: [brief.md, domain 1](../brief.md). This note holds the analysis.

## Questions to answer
- For each row of the brief's hardware table: what the execution stack is, what our engine would call, and what we would write ourselves
- Which backends are realistic for v1 given one developer and rented GPUs? Which are later or never?
- How to detect devices, VRAM/RAM, compute capability / GPU arch, and driver/runtime versions on each platform
- Multi-GPU topology (NVLink, PCIe) detection: needed in v1 or only interface-ready?
- GPU memory allocation strategy and fragmentation: pool design used by vLLM, llama.cpp, TensorRT-LLM
- Host-device transfer: pinned memory, async copies, overlap
- Fallback policy when an accelerator is missing: what is allowed, what must fail loudly
- What the backend interface (ExecutionBackend contract) should contain; compare ONNX Runtime execution providers and the ggml backend interface

## Sources to start from
- CUDA C++ Programming Guide; HIP Programming Guide; ROCm compatibility matrix
- oneAPI / SYCL and OpenVINO docs; Apple Metal and MLX docs
- ARM Compute Library and KleidiAI; Qualcomm QNN SDK docs
- ONNX Runtime execution providers; llama.cpp ggml backend sources

## Findings
_(to write: facts with links, versions and dates; mark anything not verified)_

## Options
_(to write: each option with its trade-offs: effort, performance, portability, learning value)_

## Recommendation
_(to write: the choice, and why)_

## Impact on the PRD
_(to write: requirements to add, change or drop; risks; open questions)_
