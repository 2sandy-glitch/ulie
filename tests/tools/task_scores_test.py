#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tests for tools/quality/tasks/task_scores.py (T50): asking a server, scoring saved answers and
comparing two models. The server and the problems are made up, and no answer is run: a stand-in for
the sandbox judges the code (task_sandbox_test.py tests the real one).
Run: python3 tests/tools/task_scores_test.py
"""

import contextlib
import dataclasses
import gzip
import hashlib
import http.server
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "quality" / "tasks"))
import problems  # noqa: E402
import sandbox  # noqa: E402
import task_scores  # noqa: E402

MATHS = [{"question": f"What is {i} + {i}?", "answer": f"{i} + {i} = {2 * i}\n#### {2 * i}"} for i in range(1, 100)]
CODE = [{"task_id": f"t/{i}", "prompt": f"def f{i}():\n    '''Returns {i}.'''\n", "entry_point": f"f{i}",
         "canonical_solution": f"    return {i}\n", "test": f"def check(f):\n    assert f() == {i}\n"}
        for i in range(4)]


class Model(http.server.BaseHTTPRequestHandler):
    """Answers with `replies`, by the last line of the question; without one, the right number."""

    def do_GET(self):
        self.reply(200, {"data": [{"id": "tiny", "created": id(self.server), "ulie": {"dtype": self.server.dtype}}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        text = self.server.replies.get(len(self.server.requests), "Answer: 2")
        if text is None:
            self.reply(503, {"error": {"message": "the queue is full"}})
        else:
            self.reply(200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": 9, "completion_tokens": 4}})

    def reply(self, status, body):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def log_message(self, *args):
        pass


class NoContainer:
    """Says that an answer passes when it holds the reference line. Runs nothing."""

    def prove(self):
        pass

    def run(self, pieces):
        (_, question), (_, code), (_, checks) = pieces
        number = question.split("Returns ")[1].split(".")[0]
        assert checks.endswith(f"\ncheck(f{number})\n"), checks
        passed = f"return {number}" in code
        return sandbox.Verdict(passed, "" if passed else "AssertionError in checks", 0.1, b"")


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        sets = {name: self.made_up(name, data) for name, data in
                (("maths", "\n".join(map(json.dumps, MATHS)).encode()),
                 ("code", gzip.compress("\n".join(map(json.dumps, CODE)).encode())))}
        self.patch(problems, "SETS", sets)
        self.patch(sandbox, "Sandbox", NoContainer)

    def patch(self, *args):
        patcher = mock.patch.object(*args)
        patcher.start()
        self.addCleanup(patcher.stop)

    def made_up(self, name, data):
        path = self.folder / name
        path.write_bytes(data)
        return dataclasses.replace(problems.SETS[name], url=path.as_uri(), sha256=hashlib.sha256(data).hexdigest())

    def run_tool(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = task_scores.main([*map(str, args), "--data", str(self.folder / "data")])
        return code, out.getvalue(), err.getvalue()


class Generate(Case):
    def setUp(self):
        super().setUp()
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
        self.server.requests, self.server.replies, self.server.dtype = [], {}, "bf16"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.output = self.folder / "answers.json"

    def generate(self, *args):
        return self.run_tool("generate", "--url", f"http://127.0.0.1:{self.server.server_port}", "--name", "tiny-bf16",
                             "--server-command", "ulie serve --port 0", "--output", self.output, *args)

    def test_the_request(self):
        self.assertEqual(self.generate("--sets", "maths")[0], 0)
        self.assertEqual(self.server.requests[0], {
            "model": "tiny", "temperature": 0, "max_tokens": problems.SETS["maths"].max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user",
                          "content": problems.SETS["maths"].ask({"question": "What is 1 + 1?"})}]})
        self.assertEqual(len(self.server.requests), 3)  # lines 1, 34 and 67 of 99

    def test_the_file_holds_what_a_repeat_needs(self):
        self.assertEqual(self.generate("--machine", "pc-0")[0], 0)
        saved = json.loads(self.output.read_text())
        self.assertEqual([saved[k] for k in ("name", "machine", "server_command", "users")],
                         ["tiny-bf16", "pc-0", "ulie serve --port 0", 1])
        self.assertEqual(saved["server"], {"id": "tiny", "ulie": {"dtype": "bf16"}})
        for name, s in problems.SETS.items():
            self.assertEqual({k: saved["sets"][name][k] for k in ("url", "sha256", "prompt")},
                             {"url": s.url, "sha256": s.sha256, "prompt": s.prompt})
            self.assertEqual(saved["sets"][name]["request"]["max_tokens"], s.max_tokens)
        self.assertEqual({name: list(answers) for name, answers in saved["answers"].items()},
                         {"maths": ["gsm8k/1", "gsm8k/34", "gsm8k/67"], "code": ["t/0", "t/1", "t/2", "t/3"]})
        answer = saved["answers"]["maths"]["gsm8k/1"]
        self.assertGreaterEqual(answer.pop("seconds"), 0)
        self.assertEqual(answer, {"text": "Answer: 2", "finish_reason": "stop", "prompt_tokens": 9,
                                  "completion_tokens": 4})

    def test_a_failed_run_goes_on_where_it_stopped(self):
        self.server.replies = {3: None}
        code, _, err = self.generate()
        self.assertEqual(code, 1)
        self.assertIn("the queue is full", err)
        self.assertEqual(len(json.loads(self.output.read_text())["answers"]["maths"]), 2)
        self.assertEqual(self.generate()[0], 0)
        self.assertEqual(len(self.server.requests), 3 + 5)

    def test_never_mixes_two_models_in_one_file(self):
        self.assertEqual(self.generate()[0], 0)
        before = self.output.read_bytes()
        self.server.dtype = "int8"
        code, _, err = self.generate()
        self.assertEqual(code, 1)
        self.assertIn("other settings", err)
        self.assertEqual(self.output.read_bytes(), before)

    def test_several_users_ask_every_problem_once(self):
        self.assertEqual(self.generate("--users", "4")[0], 0)
        self.assertEqual(len(self.server.requests), 7)
        self.assertEqual(json.loads(self.output.read_text())["users"], 4)

    def test_no_server(self):
        code, _, err = self.run_tool("generate", "--url", "http://127.0.0.1:1", "--name", "x",
                                     "--server-command", "none", "--output", self.output)
        self.assertEqual(code, 1)
        self.assertIn("127.0.0.1:1", err)
        self.assertFalse(self.output.exists())


class Score(Case):
    def answers(self, name, maths, code, **changes):
        """A saved file: maths as (text, finish_reason) for lines 1, 34 and 67; code as texts."""
        sets = {n: task_scores.describe(s) for n, s in problems.SETS.items()}
        saved = {"format": task_scores.ANSWERS, "name": name, "sets": sets,
                 "answers": {"maths": {i: {"text": t, "finish_reason": r} for i, (t, r) in
                                       zip(("gsm8k/1", "gsm8k/34", "gsm8k/67"), maths)},
                             "code": {f"t/{i}": {"text": t, "finish_reason": "stop"} for i, t in enumerate(code)}},
                 **changes}
        path = self.folder / f"{name}.json"
        path.write_text(json.dumps(saved))
        return path

    def solve(self, *numbers):
        return [f"```python\ndef f{i}():\n    return {i if i in numbers else -1}\n```" for i in range(4)]

    def test_counts_of_one_file(self):
        path = self.answers("bf16", [("Answer: 2", "stop"), ("Answer: 60", "stop"), ("It is 134, so", "length")],
                            [*self.solve(0, 1)[:3], "no code"])
        out = self.folder / "scores.json"
        code, text, _ = self.run_tool("score", path, "--output", out)
        self.assertEqual(code, 0)
        self.assertRegex(text, r"bf16 +1/3 +1 +1 +1\n")
        self.assertRegex(text, r"bf16 +2/4 +1 +1 +0\n")
        scores = json.loads(out.read_text())
        self.assertEqual(scores["sets"]["maths"]["scores"], [{"solved": 1, "wrong": 1, "unreadable": 1, "cut": 1}])
        self.assertEqual(scores["sets"]["maths"]["outcomes"]["gsm8k/34"], ["wrong: read 60, not 68"])
        self.assertEqual(scores["sets"]["code"]["outcomes"]["t/2"], ["wrong: AssertionError in checks"])
        self.assertEqual(scores["sets"]["code"]["outcomes"]["t/3"], ["unreadable"])
        self.assertEqual(scores["models"][0]["answers_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(scores["image"], sandbox.IMAGE)
        self.assertNotIn("It is 134", out.read_text())  # no text of a model in the scores

    def test_comparison_of_two_files(self):
        right = [("Answer: 2", "stop"), ("Answer: 68", "stop"), ("Answer: 134", "stop")]
        first = self.answers("bf16", right, self.solve(0, 1, 2))
        second = self.answers("int8", [right[0], ("Answer: 6", "stop"), ("", "stop")], self.solve(1, 2, 3))
        out = self.folder / "scores.json"
        code, text, _ = self.run_tool("score", first, second, "--output", out)
        self.assertEqual(code, 0)
        found = json.loads(out.read_text())["sets"]
        self.assertEqual(found["maths"]["comparison"], {"only_first": ["gsm8k/34", "gsm8k/67"], "only_second": [],
                                                        "p": 0.5, "same_text": 1})
        self.assertEqual(found["code"]["comparison"], {"only_first": ["t/0"], "only_second": ["t/3"], "p": 1.0,
                                                       "same_text": 2})
        self.assertRegex(text, r"solved only by bf16: 2, only by int8: 0, exact McNemar p = 0\.5")
        self.assertIn("a difference of a few problems is no finding", text)
        self.assertIn(f"fewer than {problems.FEWEST_FOR_5_PERCENT}", text)

    def test_refuses_code_without_a_container(self):
        path = self.answers("bf16", [("Answer: 2", "stop")] * 3, self.solve())
        out = self.folder / "scores.json"
        refusal = sandbox.SandboxMissing("Docker does not run here")
        with mock.patch.object(NoContainer, "prove", side_effect=refusal), mock.patch.object(NoContainer, "run") as run:
            code, text, err = self.run_tool("score", path, "--output", out)
            self.assertEqual((code, text), (1, ""))
            self.assertIn("Docker does not run here", err)
            self.assertIn("--sets maths", err)
            self.assertFalse(out.exists())
            run.assert_not_called()
            self.assertEqual(self.run_tool("score", path, "--sets", "maths", "--output", out)[0], 0)
        self.assertNotIn("image", json.loads(out.read_text()))

    def test_refuses_what_cannot_be_compared(self):
        maths, code = [("Answer: 2", "stop")] * 3, self.solve()
        good = self.answers("bf16", maths, code)
        other_prompt = json.loads(good.read_text())["sets"]
        other_prompt["maths"]["prompt"] = "Guess. {question}"
        other_data = json.loads(good.read_text())["sets"]
        other_data["code"]["sha256"] = "0" * 64
        for bad, message in ((self.answers("a", maths, code, sets=other_prompt), "not asked in the same way"),
                             (self.answers("b", maths, code, sets=other_data), "other problems"),
                             (self.answers("c", maths[:2], code), "gsm8k/67"),
                             (self.answers("d", maths, code, format="something"), "not a file of answers"),
                             (self.folder / "maths", "not a file of answers")):
            exit_code, text, err = self.run_tool("score", good, bad)
            self.assertEqual((exit_code, text), (1, ""), message)
            self.assertIn(message, err)

    def test_check_scores_the_reference_solutions(self):
        code, text, _ = self.run_tool("check")
        self.assertEqual(code, 0)
        self.assertRegex(text, r"reference +4/4 +0 +0 +0\n")
        CODE[2]["canonical_solution"], right = "    return 7\n", CODE[2]["canonical_solution"]
        try:
            problems.SETS["code"] = self.made_up("code", gzip.compress("\n".join(map(json.dumps, CODE)).encode()))
        finally:
            CODE[2]["canonical_solution"] = right
        code, text, err = self.run_tool("check")
        self.assertEqual(code, 1)
        self.assertIn("t/2: wrong: AssertionError in checks", err)


if __name__ == "__main__":
    unittest.main()
