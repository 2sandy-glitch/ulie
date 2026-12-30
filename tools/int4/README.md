# tools/int4/

**Owner:** Santhosh · **Status:** in progress · **Last updated:** 2026-12-29 · **Applies to:** v0.3

`dequant_reference.py` writes the FP32 weights of a GPTQ or AWQ INT4 checkpoint as one SHA-256 per
tensor. It follows the unpacking rule of the tools that write these files and shares no code with
ULIE. The integration test compares ULIE's own weights with them, bit for bit.

| Item | Value |
|---|---|
| Needs | Python 3.12, `numpy` (tested with 2.5.5) |
| Reads | `quant_method` `gptq` (v1, v2) and `awq` (`gemm`), one `model.safetensors` file |
| Samples | All projections of the first, middle and last layer; `--layers` picks others |

```bash
python3 -I tools/int4/dequant_reference.py MODEL_DIR > REF_DIR/qwen3-4b-awq.json
ULIE_TEST_INT4_REFERENCE=REF_DIR ctest --test-dir build/cpu -R Int4Checkpoint --output-on-failure
```

`MODEL_DIR` is the snapshot folder in the Hugging Face cache. `REF_DIR` holds one file per model,
named like its manifest in `src/models/manifests/`.
