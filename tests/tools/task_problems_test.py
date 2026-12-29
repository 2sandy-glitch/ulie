#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tests for tools/quality/tasks/problems.py (T50): pinned data, prompts, the answer readers and the
exact McNemar test. No download: the problems here are made up.
Run: python3 tests/tools/task_problems_test.py
"""

import contextlib
import dataclasses
import gzip
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "quality" / "tasks"))
import problems  # noqa: E402


class ReadNumber(unittest.TestCase):
    def assert_reads(self, number, *texts):
        for text in texts:
            self.assertEqual(problems.read_number(text), Decimal(number), text)

    def assert_unreadable(self, *texts):
        for text in texts:
            self.assertIsNone(problems.read_number(text), text)

    def test_the_asked_form(self):
        self.assert_reads("18", "16 - 3 - 4 = 9\n9 * 2 = 18\nAnswer: 18", "Answer: 18\n", "answer:18")

    def test_markup_and_units_do_not_matter(self):
        self.assert_reads("18", "**Answer:** 18", "**Answer**: $18", "Answer: \\boxed{18}", "Answer: 18.",
                          "Final answer: $\\boxed{18}$", "### Answer:\n\n**18**", "Answer: 18 dollars a day",
                          "Answer: Janet makes $18 a day.")

    def test_number_formats(self):
        self.assert_reads("60000", "Answer: 60,000", "Answer: 60000", "Answer: $60,000.00", "Answer: 60{,}000")
        self.assert_reads("-7", "Answer: -7", "Answer: x=-7")
        self.assert_reads("0.5", "Answer: 0.50")

    def test_the_last_answer_line_counts(self):
        self.assert_reads("20", "Answer: 18\nWait, that is wrong.\nAnswer: 20")

    def test_no_answer_line_is_unreadable(self):
        self.assert_unreadable("", "The result is 18.", "18", "Answer: eighteen", "Answer:")

    def test_a_line_with_two_numbers_is_unreadable(self):
        # Nothing says which one is meant, and a guess would hide a misread answer as a wrong one.
        self.assert_unreadable("Answer: 9 * 2 = 18", "Answer: 1/2", "Answer: \\frac{1}{2}", "Answer: 10-12",
                               "Answer: 2,3", "Answer: 2 hours 30 minutes", "Answer: 1,2345")

    def test_a_cut_answer_loses_its_last_line(self):
        # "18" cut after its first digit must not be read as 1.
        self.assertIsNone(problems.read_number("9 * 2 = 18\nAnswer: 1", cut=True))
        self.assertEqual(problems.read_number("Answer: 18\nAnswer: 1", cut=True), 18)


class ReadCode(unittest.TestCase):
    CODE = "def add(a, b):\n    return a + b"

    def test_a_fenced_block(self):
        for opening in ("```python", "```", "```py", "``` Python"):
            text = f"Here it is:\n\n{opening}\n{self.CODE}\n```\nIt adds two numbers."
            self.assertEqual(problems.read_code(text, "add"), self.CODE)

    def test_the_first_block_that_defines_the_function(self):
        text = f"```python\nprint(add(1, 2))\n```\n```python\n{self.CODE}\n```\n```python\ndef add(a, b): ...\n```"
        self.assertEqual(problems.read_code(text, "add"), self.CODE)

    def test_a_block_without_an_end_goes_to_the_end_of_the_answer(self):
        self.assertEqual(problems.read_code(f"```python\n{self.CODE}", "add"), self.CODE)

    def test_a_block_inside_a_list_loses_its_indent(self):
        text = "1. The function:\n   ```python\n   def add(a, b):\n       return a + b\n   ```"
        self.assertEqual(problems.read_code(text, "add"), self.CODE)

    def test_helpers_and_imports_stay(self):
        code = f"import math\n\ndef helper():\n    pass\n\n{self.CODE}"
        self.assertEqual(problems.read_code(f"```python\n{code}\n```", "add"), code)

    def test_unreadable(self):
        for text in ("", self.CODE, "```python\nreturn a + b\n```", "```python\ndef add_all(a, b): pass\n```",
                     "```python\nclass Solution:\n    def add(self, a, b): pass\n```"):
            self.assertIsNone(problems.read_code(text, "add"), text)


class McNemar(unittest.TestCase):
    def test_hand_worked_cases(self):
        # Two-sided exact binomial test on the problems that only one model solves: twice the chance of
        # at most min(b, c) heads in b + c throws of a fair coin, and never more than 1.
        for b, c, p in ((0, 0, 1), (1, 0, 1), (3, 3, 1),
                        (5, 0, 2 / 32), (6, 0, 2 / 64),
                        (7, 1, 2 * (1 + 8) / 256),
                        (10, 2, 2 * (1 + 12 + 66) / 4096)):
            self.assertAlmostEqual(problems.mcnemar(b, c), p, places=12)
            self.assertAlmostEqual(problems.mcnemar(c, b), p, places=12)

    def test_a_published_example(self):
        # b = 2, c = 9, p = 0.06543 in the vignette "Exact McNemar's Test" of the R package exact2x2:
        # https://cran.r-project.org/web/packages/exact2x2/vignettes/exactMcNemar.pdf
        self.assertAlmostEqual(problems.mcnemar(2, 9), 0.06543, places=5)

    def test_many_problems(self):
        self.assertEqual(problems.mcnemar(600, 600), 1)
        self.assertLess(problems.mcnemar(600, 300), 1e-20)

    def test_fewest_disagreements_that_can_reach_5_percent(self):
        self.assertGreater(problems.mcnemar(problems.FEWEST_FOR_5_PERCENT - 1, 0), 0.05)
        self.assertLess(problems.mcnemar(problems.FEWEST_FOR_5_PERCENT, 0), 0.05)


class Sets(unittest.TestCase):
    def test_what_is_pinned(self):
        for s in problems.SETS.values():
            self.assertRegex(s.url, r"^https://raw\.githubusercontent\.com/openai/[\w-]+/[0-9a-f]{40}/")
            self.assertRegex(s.sha256, r"^[0-9a-f]{64}$")
            self.assertEqual(s.licence, "MIT")
            self.assertEqual(s.prompt.count("{question}"), 1)

    def test_maths_takes_every_33rd_line(self):
        lines = [json.dumps({"question": f"How many? {i}", "answer": f"Steps <<1+1=2>>\n#### {i},000"})
                 for i in range(1, 1320)]
        found = problems.parse_maths("\n".join(lines).encode())
        self.assertEqual(len(found), 40)
        self.assertEqual([p["id"] for p in found[:2]] + [found[-1]["id"]], ["gsm8k/1", "gsm8k/34", "gsm8k/1288"])
        self.assertEqual((found[1]["question"], found[1]["result"]), ("How many? 34", 34000))

    def test_code_takes_every_problem(self):
        row = {"task_id": "HumanEval/0", "prompt": "def f():\n", "canonical_solution": "    return 1\n",
               "test": "def check(candidate): pass\n", "entry_point": "f"}
        found = problems.parse_code(gzip.compress((json.dumps(row) + "\n").encode()))
        self.assertEqual(found, [{"id": "HumanEval/0", "question": "def f():\n", "function": "f",
                                  "tests": "def check(candidate): pass\n", "reference": "    return 1\n"}])

    def test_ask_keeps_braces_of_the_question(self):
        s = dataclasses.replace(problems.SETS["code"], prompt="Do this:\n{question}!")
        self.assertEqual(s.ask({"question": "{x: {question}}"}), "Do this:\n{x: {question}}!")


class Load(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        content = gzip.compress(b'{"task_id": "t/0", "prompt": "p", "canonical_solution": "c", "test": "t", '
                                b'"entry_point": "f"}\n')
        source = self.folder / "source.gz"
        source.write_bytes(content)
        self.set = dataclasses.replace(problems.SETS["code"], url=source.as_uri(),
                                       sha256=hashlib.sha256(content).hexdigest())
        self.data = self.folder / "data"

    def load(self, problem_set):
        with contextlib.redirect_stderr(io.StringIO()) as log:
            return problems.load(problem_set, self.data), log.getvalue()

    def test_downloads_once(self):
        found, log = self.load(self.set)
        self.assertEqual(found[0]["id"], "t/0")
        self.assertIn(self.set.url, log)
        os.unlink(self.folder / "source.gz")
        self.assertEqual(self.load(self.set), (found, ""))

    def test_refuses_another_file(self):
        with self.assertRaisesRegex(problems.DataError, "SHA-256"):
            self.load(dataclasses.replace(self.set, sha256="0" * 64))
        self.assertFalse(self.data.exists())

    def test_refuses_a_file_that_changed_on_disk(self):
        self.load(self.set)
        next(self.data.iterdir()).write_bytes(b"changed")
        with self.assertRaisesRegex(problems.DataError, "SHA-256"):
            self.load(self.set)


if __name__ == "__main__":
    unittest.main()
