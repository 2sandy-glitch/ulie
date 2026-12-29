# SPDX-License-Identifier: Apache-2.0
"""The problem sets of the task scores (T50): where they come from, how they are asked, how an answer
is read, and the test for a difference. README.md gives the reasons. Nothing here runs an answer.
"""

import dataclasses
import gzip
import hashlib
import json
import re
import sys
import textwrap
import urllib.request
from collections.abc import Callable
from decimal import Decimal
from math import comb
from pathlib import Path

# With fewer problems than this that only one model solves, the exact test cannot give p < 0.05.
FEWEST_FOR_5_PERCENT = 6


class DataError(Exception):
    """A problem file that is not the pinned one."""


@dataclasses.dataclass(frozen=True)
class ProblemSet:
    title: str
    url: str
    sha256: str
    licence: str
    prompt: str
    max_tokens: int
    parse: Callable[[bytes], list[dict]]

    def ask(self, problem: dict) -> str:
        """The message for the model."""
        return self.prompt.replace("{question}", problem["question"])


def _rows(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.decode("utf-8").strip().split("\n")]


def parse_maths(data: bytes) -> list[dict]:
    """Every 33rd problem of the test split, starting with its first line: 40 of 1,319."""
    return [{"id": f"gsm8k/{33 * i + 1}", "question": row["question"],
             "result": int(row["answer"].split("####")[1].replace(",", ""))}
            for i, row in enumerate(_rows(data)[::33])]


def parse_code(data: bytes) -> list[dict]:
    """All 164 problems. A problem is the start of a function; its tests call `check(function)`."""
    return [{"id": row["task_id"], "question": row["prompt"], "function": row["entry_point"],
             "tests": row["test"], "reference": row["canonical_solution"]}
            for row in _rows(gzip.decompress(data))]


SETS = {
    "maths": ProblemSet(
        title="GSM8K, every 33rd problem of the test split",
        url="https://raw.githubusercontent.com/openai/grade-school-math/"
            "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
        sha256="3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
        licence="MIT",
        prompt="Solve this problem step by step. Then write the result on a last line of its own, as "
               "a number without a unit, in this form:\nAnswer: <number>\n\n{question}",
        max_tokens=1024,
        parse=parse_maths),
    "code": ProblemSet(
        title="HumanEval, all problems",
        url="https://raw.githubusercontent.com/openai/human-eval/"
            "b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz",
        sha256="b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
        licence="MIT",
        prompt="Complete this Python function. Reply with one Python code block that holds the whole "
               "function and the imports it needs. Use only the standard library.\n\n"
               "```python\n{question}```",
        max_tokens=1024,
        parse=parse_code),
}


def load(problem_set: ProblemSet, folder: Path) -> list[dict]:
    """The problems of a set. Its file is downloaded into folder once and checked every time."""
    name = problem_set.url.rsplit("/", 1)[1]
    path = folder / f"{problem_set.sha256[:12]}-{name}"
    where = str(path)
    if path.exists():
        data = path.read_bytes()
    else:
        where = problem_set.url
        print(f"downloading {where}", file=sys.stderr)
        with urllib.request.urlopen(where, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != problem_set.sha256:
        raise DataError(f"{where}: the SHA-256 is not the pinned one, {problem_set.sha256}")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_bytes(data)
        part.replace(path)
    return problem_set.parse(data)


_ANSWER_LINE = re.compile(r"answer\s*:\s*([^\n]*)", re.IGNORECASE)
_NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?", re.ASCII)
_MARKS = re.compile(r"[*_`$\\{}]")  # around the number: **18**, $18, \boxed{18}


def read_number(text: str, cut: bool = False) -> Decimal | None:
    """The number after the last "Answer:", or None when the answer cannot be read.

    It must be the only number on its line: with two, nothing says which one is meant. An answer that
    was cut at the token limit loses its last line, because a cut "18" would read as 1.
    """
    if cut:
        text = text[:text.rfind("\n") + 1]
    lines = _ANSWER_LINE.findall(_MARKS.sub(" ", text.replace("{,}", ",")))
    numbers = _NUMBER.findall(lines[-1]) if lines else []
    return Decimal(numbers[0].replace(",", "")) if len(numbers) == 1 else None


def read_code(text: str, function: str) -> str | None:
    """The first fenced code block that defines the function, or None when there is none."""
    defines = re.compile(rf"^def {re.escape(function)}\b", re.MULTILINE)
    block = None
    for line in [*text.split("\n"), "```"]:  # the added fence ends a block that was cut off
        if not line.lstrip().startswith("```"):
            if block is not None:
                block.append(line)
        elif block is None:
            block = []
        else:
            code = textwrap.dedent("\n".join(block))
            if defines.search(code):
                return code
            block = None
    return None


def mcnemar(first_only: int, second_only: int) -> float:
    """p of the two-sided exact McNemar test, from the problems that only one of two models solves.

    If the models were equally good, each such problem would be a fair coin throw. p is the chance of a
    split at least this uneven. https://doi.org/10.1007/BF02295996, with exact binomial sums.
    """
    n = first_only + second_only
    tail = sum(comb(n, i) for i in range(min(first_only, second_only) + 1))
    return min(1.0, 2 * tail / 2**n)
