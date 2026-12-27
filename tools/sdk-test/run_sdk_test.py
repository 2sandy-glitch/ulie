# SPDX-License-Identifier: Apache-2.0
"""Official openai Python SDK compatibility test for the ULIE server (T17, FR-A02, FR-A30).

Two ways to run it (Python 3.12 venv from tools/sdk-test/requirements.txt):

  # against a server that is already running
  python run_sdk_test.py --base-url http://127.0.0.1:8000/v1 --api-key "$ULIE_API_KEY"

  # start `ulie serve` on a free port, test it, then stop it with SIGTERM (or CTRL_BREAK)
  python run_sdk_test.py --launch build/cpu/apps/ulie/ulie -- --fake-engine

With --launch, a random API key is passed in ULIE_API_KEY and the server must exit 0 after the
drain. Checks: models.list, chat.completions and completions (plain and stream, with the usage
chunk), and the SDK exception class for bad requests (400), wrong model (404) and auth (401).
The SDK's own retries are turned off (max_retries=0) so one call is one request.
Exit code 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from typing import Callable

import openai
from openai import OpenAI

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str) -> Callable[[Callable[[], str]], Callable[[], str]]:
    """Runs the decorated function as one named check and records pass or fail."""

    def wrap(fn: Callable[[], str]) -> Callable[[], str]:
        try:
            detail = fn()
            RESULTS.append((name, True, detail))
        except Exception as e:  # noqa: BLE001 - a failed check is reported, not raised
            RESULTS.append((name, False, f"{type(e).__name__}: {e}"))
        return fn

    return wrap


def run_checks(client: OpenAI, bad_key_client: OpenAI, max_tokens: int) -> None:
    model_id = ""

    @check("models.list")
    def _() -> str:
        nonlocal model_id
        models = client.models.list()
        ids = [m.id for m in models.data]
        assert len(ids) == 1, ids
        model_id = ids[0]
        return f"model id {model_id!r}"

    @check("models.retrieve")
    def _() -> str:
        m = client.models.retrieve(model_id)
        assert m.id == model_id and m.object == "model", m
        return "ok"

    messages = [{"role": "user", "content": "Say hello in one short sentence."}]

    @check("chat.completions plain")
    def _() -> str:
        r = client.chat.completions.create(
            model=model_id, messages=messages, max_tokens=max_tokens, temperature=0
        )
        choice = r.choices[0]
        assert r.object == "chat.completion", r.object
        assert choice.message.role == "assistant"
        assert isinstance(choice.message.content, str)
        assert choice.finish_reason in ("stop", "length"), choice.finish_reason
        assert r.usage is not None and r.usage.completion_tokens >= 1
        assert r.usage.total_tokens == r.usage.prompt_tokens + r.usage.completion_tokens
        return f"{choice.message.content!r} finish={choice.finish_reason} usage={r.usage.prompt_tokens}+{r.usage.completion_tokens}"

    @check("chat.completions stream + include_usage")
    def _() -> str:
        stream = client.chat.completions.create(
            model=model_id,
            messages=messages,
            max_completion_tokens=max_tokens,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
        )
        text, finish, usage, chunks = "", None, None, 0
        for chunk in stream:
            chunks += 1
            if chunk.usage is not None:
                usage = chunk.usage
                assert chunk.choices == []
                continue
            delta = chunk.choices[0].delta
            text += delta.content or ""
            finish = chunk.choices[0].finish_reason or finish
        assert finish in ("stop", "length"), finish
        assert usage is not None and usage.completion_tokens >= 1, usage
        return f"{text!r} chunks={chunks} finish={finish} usage={usage.prompt_tokens}+{usage.completion_tokens}"

    @check("chat stream matches plain (greedy)")
    def _() -> str:
        plain = client.chat.completions.create(
            model=model_id, messages=messages, max_tokens=max_tokens, temperature=0
        ).choices[0].message.content
        streamed = "".join(
            (c.choices[0].delta.content or "") if c.choices else ""
            for c in client.chat.completions.create(
                model=model_id, messages=messages, max_tokens=max_tokens, temperature=0, stream=True
            )
        )
        assert plain == streamed, (plain, streamed)
        return "identical"

    @check("completions plain")
    def _() -> str:
        r = client.completions.create(
            model=model_id, prompt="The capital of France is", max_tokens=max_tokens, temperature=0
        )
        assert r.object == "text_completion", r.object
        assert isinstance(r.choices[0].text, str)
        assert r.usage is not None and r.usage.completion_tokens >= 1
        return f"{r.choices[0].text!r} finish={r.choices[0].finish_reason}"

    @check("completions stream")
    def _() -> str:
        text, finish = "", None
        for chunk in client.completions.create(
            model=model_id, prompt="The capital of France is", max_tokens=max_tokens, stream=True
        ):
            if chunk.choices:
                text += chunk.choices[0].text
                finish = chunk.choices[0].finish_reason or finish
        assert finish in ("stop", "length"), finish
        return f"{text!r} finish={finish}"

    @check("completions with token ids")
    def _() -> str:
        r = client.completions.create(model=model_id, prompt=[1, 2, 3], max_tokens=2)
        assert r.usage.prompt_tokens == 3, r.usage
        return f"{r.choices[0].text!r}"

    @check("chat logprobs, stream equals plain")
    def _() -> str:
        args = dict(model=model_id, messages=messages, max_tokens=max_tokens, temperature=0,
                    logprobs=True, top_logprobs=3)
        choice = client.chat.completions.create(**args).choices[0]
        plain = choice.logprobs.content
        assert plain and all(len(t.top_logprobs) == 3 and t.logprob <= 0 for t in plain), plain
        # Greedy: the sampled token is the best one.
        assert all(t.top_logprobs[0].logprob == t.logprob for t in plain), plain
        text = b"".join(bytes(t.bytes) for t in plain).decode("utf-8", "replace")
        assert text.startswith(choice.message.content.rstrip("\ufffd")), (text, choice.message.content)
        streamed = []
        for c in client.chat.completions.create(**args, stream=True):
            if c.choices and c.choices[0].logprobs:
                streamed += c.choices[0].logprobs.content
        assert [(t.token, t.logprob) for t in streamed] == [(t.token, t.logprob) for t in plain]
        return f"{len(plain)} tokens, first {plain[0].token!r} {plain[0].logprob:.4f}"

    @check("completions logprobs")
    def _() -> str:
        lp = client.completions.create(
            model=model_id, prompt="The capital of France is", max_tokens=max_tokens, logprobs=2
        ).choices[0].logprobs
        n = len(lp.tokens)
        assert n >= 1 and n == len(lp.token_logprobs) == len(lp.top_logprobs) == len(lp.text_offset)
        assert lp.text_offset[0] == 0 and all(x <= 0 for x in lp.token_logprobs), lp
        return f"{n} tokens"

    @check("usage.cached_tokens, chat and completions, plain and stream")
    def _() -> str:
        # The second of two equal prompts is served from the prefix cache (on by default) in whole
        # blocks of 16 tokens; the fake engine has no cache and always reports 0.
        text = "one two three four five six seven eight " * 8
        out = []
        for create, args in (
            (client.chat.completions.create, {"messages": [{"role": "user", "content": text}]}),
            (client.completions.create, {"prompt": text}),
        ):
            args = dict(args, model=model_id, max_tokens=2)
            create(**args)
            usage = create(**args).usage
            cached = usage.prompt_tokens_details.cached_tokens
            want = 0 if model_id == "ulie-fake" else (usage.prompt_tokens - 1) // 16 * 16
            assert cached == want, (cached, want, usage)
            chunks = list(create(**args, stream=True, stream_options={"include_usage": True}))
            assert chunks[-1].usage.prompt_tokens_details.cached_tokens == want, chunks[-1].usage
            out.append(f"{cached} of {usage.prompt_tokens}")
        return ", ".join(out)

    @check("n=3 equals three runs with the seeds s, s+1, s+2")
    def _() -> str:
        args = dict(model=model_id, prompt="Once upon a time", max_tokens=max_tokens, temperature=1)
        r = client.completions.create(**args, n=3, seed=5)
        assert [c.index for c in r.choices] == [0, 1, 2], r.choices
        single = [client.completions.create(**args, seed=5 + i) for i in range(3)]
        assert [c.text for c in r.choices] == [s.choices[0].text for s in single]
        assert r.usage.prompt_tokens == single[0].usage.prompt_tokens
        assert r.usage.completion_tokens == sum(s.usage.completion_tokens for s in single)
        streamed = ["", "", ""]
        for chunk in client.completions.create(**args, n=3, seed=5, stream=True):
            for c in chunk.choices:
                streamed[c.index] += c.text
        assert streamed == [c.text for c in r.choices], streamed
        return f"{streamed!r}"

    def expect(exc: type[Exception], status: int, fn: Callable[[], object]) -> str:
        try:
            fn()
        except exc as e:
            got = getattr(e, "status_code", None)
            assert got == status, f"status {got}, want {status}"
            body = getattr(e, "body", None)
            assert isinstance(body, dict) and "message" in body and "type" in body, body
            return f"{type(e).__name__} {got} code={body.get('code')} param={body.get('param')}"
        raise AssertionError(f"no {exc.__name__} raised")

    @check("bad request: n=1000 -> BadRequestError")
    def _() -> str:
        return expect(
            openai.BadRequestError,
            400,
            lambda: client.chat.completions.create(model=model_id, messages=messages, n=1000),
        )

    @check("bad request: temperature=3 -> BadRequestError")
    def _() -> str:
        return expect(
            openai.BadRequestError,
            400,
            lambda: client.chat.completions.create(model=model_id, messages=messages, temperature=3),
        )

    @check("bad request: empty messages -> BadRequestError")
    def _() -> str:
        return expect(
            openai.BadRequestError,
            400,
            lambda: client.chat.completions.create(model=model_id, messages=[]),
        )

    @check("bad request: max_tokens over the context -> BadRequestError")
    def _() -> str:
        return expect(
            openai.BadRequestError,
            400,
            lambda: client.completions.create(model=model_id, prompt="x", max_tokens=10_000_000),
        )

    @check("unknown model -> NotFoundError")
    def _() -> str:
        return expect(
            openai.NotFoundError,
            404,
            lambda: client.chat.completions.create(model="no-such-model", messages=messages),
        )

    @check("wrong API key -> AuthenticationError")
    def _() -> str:
        return expect(openai.AuthenticationError, 401, lambda: bad_key_client.models.list())


def launch(binary: str, extra: list[str], api_key: str) -> tuple[subprocess.Popen[str], str]:
    """Starts `ulie serve --port 0` and returns the process and its base URL."""
    env = dict(os.environ)
    env["ULIE_API_KEY"] = api_key
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP  # so CTRL_BREAK reaches only the server
    proc = subprocess.Popen(
        [binary, "serve", "--port", "0", "--log-format", "text", *extra],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        creationflags=flags,
    )
    stderr_lines: list[str] = []
    threading.Thread(target=lambda: stderr_lines.extend(proc.stderr), daemon=True).start()
    deadline = time.monotonic() + 600  # a real model can take a while to load
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        if "listening on " in line:
            url = line.split("listening on ", 1)[1].split()[0]
            threading.Thread(target=lambda: proc.stdout.read(), daemon=True).start()
            return proc, url + "/v1"
    proc.kill()
    raise SystemExit("ulie serve did not print its address:\n" + "".join(stderr_lines))


def stop(proc: subprocess.Popen[str]) -> int:
    proc.send_signal(signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGTERM)
    try:
        return proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
        return -1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", help="server URL ending in /v1")
    parser.add_argument("--api-key", default=os.environ.get("ULIE_API_KEY", "none"))
    parser.add_argument("--launch", metavar="ULIE", help="start this ulie binary on a free port")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("serve_args", nargs="*", help="extra `ulie serve` flags (after --)")
    args = parser.parse_args()

    proc = None
    api_key = args.api_key
    if args.launch:
        api_key = secrets.token_urlsafe(24)
        proc, base_url = launch(args.launch, args.serve_args, api_key)
    elif args.base_url:
        base_url = args.base_url
    else:
        parser.error("give --base-url or --launch")

    print(f"openai {openai.__version__} against {base_url}")
    client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=600)
    bad = OpenAI(base_url=base_url, api_key="wrong-" + api_key, max_retries=0, timeout=60)
    try:
        run_checks(client, bad, args.max_tokens)
    finally:
        if proc is not None:
            code = stop(proc)
            RESULTS.append(("server exits 0 after SIGTERM drain", code == 0, f"exit code {code}"))

    failed = 0
    for name, ok, detail in RESULTS:
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    print(f"{len(RESULTS) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
