# ADR-0010: Model formats: safetensors, then GGUF; strict fuzzed parsers; no pickle

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Decision record | D15 in [../decisions.md](../decisions.md) (settles R7) |
| Supersedes / Amends | Replaces the pre-research "safetensors only; GGUF out of scope for v1" |

## Context
- Safetensors is the Hugging Face Hub default. It holds tensors and string metadata only, no code ([model-formats-and-loading](../research/domains/model-formats-and-loading.md)).
- GGUF is llama.cpp's single-file format, common for CPU use. It allows a fair comparison with llama.cpp (D20). It has 30+ quant types, each needing its own kernels.
- Q4_K_M files contain Q4_K, Q5_K and Q6_K tensors, so all three are needed to read them ([llama-cpp](../research/engines/llama-cpp.md)).
- The biggest real security risk is the model file. Pickle can run any code; even PyTorch's `weights_only=True` was bypassed (CVE-2025-32434) ([security-and-supply-chain](../research/domains/security-and-supply-chain.md)).
- The formats are safe; sloppy parsers are not. llama.cpp's GGUF parser had several CVEs in 2025-2026, and third-party safetensors readers had out-of-bounds bugs ([security-and-supply-chain](../research/domains/security-and-supply-chain.md)).

## Decision drivers
- Load the models people actually download.
- Hostile model files must not crash or take over the host.
- Format parsing stays separate from backends (brief).

## Options considered
| Option | Pros | Cons |
|---|---|---|
| Safetensors only | Smallest scope | No GGUF; unfair llama.cpp comparison; misses CPU users |
| Safetensors and GGUF both from v0.1 | Broad early | GGUF kernels are the real cost; delays the core |
| **Safetensors at v0.1; GGUF as v1.0 Should** | Core first; GGUF before v1 | GGUF arrives late |
| Reuse ggml's GGUF parser | Less code | Its CVE history; we must own validation |
| Load pickle with an allow-list | More checkpoints load | Not a safe boundary (proven bypasses) |

## Decision
- A `WeightSource` interface produces named tensors. Backends never parse files.
- **Safetensors (Must, v0.1):** own strict C++ reader. 100 MB header cap; checked arithmetic on `dtype_size x shape`; no holes or overlaps; offsets inside the file; dtype allow-list; mmap; sharded index.
- **GGUF (Should, v1.0):** own v3 reader, bit-compatible with ggml block layouts; ggml (MIT) as reference and test oracle. Types: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K. CPU first, then CUDA.
- **Both parsers are fuzzed** with libFuzzer + ASan/UBSan from v0.1, and in CI with ClusterFuzzLite.
- **Pickle is refused** with a clear error. An offline `tools/convert_to_safetensors.py` (PyTorch >= 2.6) helps users convert. No `trust_remote_code`.
- ONNX, TensorRT plans and MLX are not input formats.

## Consequences
**Good**
- Safe-by-default loading; a clear security story.
- GGUF gives a like-for-like benchmark with llama.cpp.

**Bad**
- Two readers and a fuzzing set-up to maintain.
- Three K-quant kernels just to read Q4_K_M files.
- Users with `.bin` checkpoints must convert first.

**Risks**
| Risk | Mitigation |
|---|---|
| Memory bug in our parser | Fuzz + sanitizers from v0.1; strict caps; optional child-process validation ([feasibility](../research/feasibility.md), risk 6) |
| GGUF dequant mismatch | Compare every block type against ggml's reference output |

## How we check it
- Fuzz targets for both readers run in CI with no crash or sanitizer report. Safetensors from v0.1; GGUF when it lands.
- Malformed-file test set (overflowing shape, overlapping offsets, offset past EOF, huge tensor count) is rejected with an error. v0.1.
- Loading a `.bin` / `.pt` file returns a clear "pickle not supported" error. v0.1.
- GGUF: dequantized tensors equal ggml's output bit for bit; a Q4_K_M model's greedy output matches llama.cpp. v1.0.

## Links
- [model-formats-and-loading](../research/domains/model-formats-and-loading.md) (R7 recommendation)
- [security-and-supply-chain](../research/domains/security-and-supply-chain.md)
- [llama-cpp](../research/engines/llama-cpp.md)
- [quantization-and-optimization](../research/domains/quantization-and-optimization.md)
- [recommended-stack](../research/recommended-stack.md), sections 5, 8 and 11
- [research README](../research/README.md), row R7
