# tools/sdk-test/

**Owner:** Santhosh · **Status:** in progress (T17) · **Last updated:** 2026-12-02 · **Applies to:** v0.1.0 (December 2026)

The official `openai` Python SDK run against `ulie serve` (FR-A02, FR-A30). Python is used here
for tests only; the server has no Python at run time.

| File | What it is |
|---|---|
| `requirements.in` | The direct pin: `openai==3.61.0` |
| `requirements.txt` | Every package pinned, compiled with `uv pip compile` (Python 3.12) |
| `run_sdk_test.py` | The checks: models, chat and completions (plain and stream, usage chunk), error classes |

## Run it

```sh
make sdk-venv                                   # once: tools/sdk-test/.venv with uv
# against the fake engine (no model needed), the same as `ctest -L sdk`:
tools/sdk-test/.venv/bin/python tools/sdk-test/run_sdk_test.py \
  --launch build/cpu/apps/ulie/ulie -- --fake-engine
# against a real model:
tools/sdk-test/.venv/bin/python tools/sdk-test/run_sdk_test.py \
  --launch build/cpu/apps/ulie/ulie -- --model ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/<sha>
# against a server you started yourself:
tools/sdk-test/.venv/bin/python tools/sdk-test/run_sdk_test.py \
  --base-url http://127.0.0.1:8000/v1 --api-key "$ULIE_API_KEY"
```

`--launch` starts `ulie serve --port 0` with a random `ULIE_API_KEY`, reads the printed address,
runs the checks, then stops the server with SIGTERM and checks that it exits 0 after the drain.

To move the pin: edit `requirements.in`, then
`uv pip compile requirements.in --python-version 3.12 -o requirements.txt`.
