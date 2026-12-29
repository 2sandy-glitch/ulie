#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Task scores (T50): does a quantised model still solve the problems that its original solves?

  python3 task_scores.py generate --url http://127.0.0.1:8000 --name bf16 --output bf16.json \\
      --server-command "ulie serve --gpu-weight-dtype bf16, commit 1234567"
  python3 task_scores.py score bf16.json int8.json --output scores.json
  python3 task_scores.py check

generate asks a running OpenAI-compatible server and saves its answers; it runs none of them. score
needs no model, so it can work on another machine. It runs the answers to the coding problems as
hostile code, in a closed container (sandbox.py), and refuses when there is none. check scores the
reference solutions, which must all pass. Standard library only; README.md has the reasons.
"""

import argparse
import datetime
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import problems
import sandbox

ANSWERS = "ulie-task-answers-1"
SCORES = "ulie-task-scores-1"
NOTES = f"""\
Unreadable answers count as not solved. cut: answers that ended at the token limit.
Sets of this size are noisy: a difference of a few problems is no finding. With fewer than \
{problems.FEWEST_FOR_5_PERCENT} problems
that only one of the models solves, the test cannot give p < 0.05 at all."""
SOLVED, UNREADABLE = "solved", "unreadable"  # any other outcome starts with "wrong"


class TaskError(Exception):
    """The run cannot go on. The message says why."""


def write_json(path: Path, value: dict) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    part.replace(path)


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def read_answers(path: Path) -> dict:
    try:
        file = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        file = {}
    if file.get("format") != ANSWERS:
        raise TaskError(f"{path} is not a file of answers from this version of the tool")
    return file


def show_progress(name: str, done: int, total: int) -> None:
    if done % 20 == 0 or done == total:
        print(f"{name}: {done} of {total}", file=sys.stderr, flush=True)


def describe(s: problems.ProblemSet) -> dict:
    """How a set is asked. Two files can be compared only if this is the same in both."""
    return {"title": s.title, "url": s.url, "sha256": s.sha256, "prompt": s.prompt,
            "request": {"temperature": 0, "max_tokens": s.max_tokens,
                        "chat_template_kwargs": {"enable_thinking": False}}}


def call(url: str, body: dict | None = None) -> dict:
    request = urllib.request.Request(url, None if body is None else json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        raise TaskError(f"{url}: status {e.code}: {e.read(1000).decode('utf-8', 'replace')}") from e
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise TaskError(f"{url}: {e}") from e


def ask(url: str, model: str, s: problems.ProblemSet, problem: dict) -> dict:
    start = time.monotonic()
    reply = call(url + "/v1/chat/completions",
                 {"model": model, "messages": [{"role": "user", "content": s.ask(problem)}],
                  **describe(s)["request"]})
    choice, usage = reply["choices"][0], reply.get("usage") or {}
    return {"text": choice["message"]["content"] or "", "finish_reason": choice["finish_reason"],
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "seconds": round(time.monotonic() - start, 3)}


def generate(args: argparse.Namespace) -> int:
    url = args.url.rstrip("/")
    card = call(url + "/v1/models")["data"][0]
    header = {"format": ANSWERS, "name": args.name, "machine": args.machine,
              "server_command": args.server_command, "users": args.users,
              "server": {k: v for k, v in card.items() if k != "created"},  # the time of its start
              "sets": {name: describe(problems.SETS[name]) for name in args.sets}}
    saved = {**header, "created": now(), "answers": {name: {} for name in args.sets}}
    if args.output.exists():  # a run that stopped goes on
        saved = read_answers(args.output)
        if {k: saved.get(k) for k in header} != header:
            raise TaskError(f"{args.output} holds answers with other settings. Give another --output")
    asked = {name: problems.load(problems.SETS[name], args.data) for name in args.sets}
    for name, found in asked.items():
        done = saved["answers"][name]
        todo = [p for p in found if p["id"] not in done]
        with ThreadPoolExecutor(args.users) as pool:
            replies = pool.map(lambda p, s=problems.SETS[name]: ask(url, card["id"], s, p), todo)
            for problem, answer in zip(todo, replies):
                done[problem["id"]] = answer
                write_json(args.output, saved)  # every time, so that a lost connection costs one answer
                show_progress(name, len(done), len(found))
        tokens = sum(a["completion_tokens"] or 0 for a in done.values())
        print(f"{name}: {len(done)} answers, {tokens} tokens")
    return 0


def judge_maths(problem: dict, text: str, cut: bool, box: sandbox.Sandbox) -> str:
    number = problems.read_number(text, cut)
    if number is None:
        return UNREADABLE
    return SOLVED if number == problem["result"] else f"wrong: read {number}, not {problem['result']}"


def judge_code(problem: dict, text: str, cut: bool, box: sandbox.Sandbox) -> str:
    code = problems.read_code(text, problem["function"])
    if code is None:
        return UNREADABLE
    verdict = box.run([("question", problem["question"]), ("answer", code),
                       ("checks", f"{problem['tests']}\ncheck({problem['function']})\n")])
    return SOLVED if verdict.passed else f"wrong: {verdict.reason}"


JUDGES = {"maths": judge_maths, "code": judge_code}


def judge_all(name: str, found: list[dict], files: list[dict], jobs: int,
              box: sandbox.Sandbox) -> dict[str, list[str]]:
    """The outcomes of every problem, one per file. The same answer in two files is judged once."""
    def key(file, problem):
        answer = file["answers"][name][problem["id"]]
        return problem["id"], answer["text"], answer["finish_reason"] == "length"

    todo = {key(file, p): p for p in found for file in files}
    judged = {}
    with ThreadPoolExecutor(jobs) as pool:
        results = pool.map(lambda k: JUDGES[name](todo[k], k[1], k[2], box), todo)
        for k, outcome in zip(todo, results):
            judged[k] = outcome
            show_progress(name, len(judged), len(todo))
    return {p["id"]: [judged[key(file, p)] for file in files] for p in found}


def summarise(name: str, files: list[dict], outcomes: dict[str, list]) -> dict:
    """The counts of a set, and with two files the comparison."""
    answers = [file["answers"][name] for file in files]
    scores = []
    for i, given in enumerate(answers):
        mine = [o[i] for o in outcomes.values()]
        solved, unreadable = mine.count(SOLVED), mine.count(UNREADABLE)
        scores.append({"solved": solved, "wrong": len(mine) - solved - unreadable,
                       "unreadable": unreadable,
                       "cut": sum(given[p]["finish_reason"] == "length" for p in outcomes)})
    found = {"title": problems.SETS[name].title, "problems": len(outcomes), "scores": scores}
    if len(files) == 2:
        first = [p for p, o in outcomes.items() if o[0] == SOLVED != o[1]]
        second = [p for p, o in outcomes.items() if o[1] == SOLVED != o[0]]
        same = sum(answers[0][p]["text"] == answers[1][p]["text"] for p in outcomes)
        found["comparison"] = {"only_first": first, "only_second": second,
                               "p": problems.mcnemar(len(first), len(second)), "same_text": same}
    return {**found, "outcomes": outcomes}


def show(name: str, files: list[dict], found: dict) -> None:
    names = [file["name"] for file in files]
    width = max(map(len, names))
    print(f"{name}: {found['title']}\n  {'':{width}}  {'solved':>9} {'wrong':>6} {'unreadable':>11} {'cut':>4}")
    for label, s in zip(names, found["scores"]):
        solved = f"{s['solved']}/{found['problems']}"
        print(f"  {label:{width}}  {solved:>9} {s['wrong']:>6} {s['unreadable']:>11} {s['cut']:>4}")
    if "comparison" in found:
        c = found["comparison"]
        print(f"  solved only by {names[0]}: {len(c['only_first'])}, "
              f"only by {names[1]}: {len(c['only_second'])}, exact McNemar p = {c['p']:.3g}\n"
              f"  word for word the same answer: {c['same_text']}")
    print()


def open_box(names: list[str]) -> sandbox.Sandbox:
    box = sandbox.Sandbox()
    if "code" in names:
        try:
            box.prove()
        except sandbox.SandboxError as e:
            raise TaskError(f"no code was run: {e}\nThe maths problems need no container: --sets maths") from e
    return box


def score(args: argparse.Namespace) -> int:
    if len(args.files) > 2:
        raise TaskError("score takes one file, or two to compare")
    files = [read_answers(path) for path in args.files]
    names = args.sets or list(files[0]["sets"])
    loaded = {name: problems.load(problems.SETS[name], args.data) for name in names}
    for name, found in loaded.items():
        for path, file in zip(args.files, files):
            if file["sets"].get(name, {}).get("sha256") != problems.SETS[name].sha256:
                raise TaskError(f"{path}: the answers to '{name}' are missing or belong to other problems")
            missing = [p["id"] for p in found if p["id"] not in file["answers"][name]]
            if missing:
                raise TaskError(f"{path}: {len(missing)} answers are missing, the first is {missing[0]}")
        if files[0]["sets"][name] != files[-1]["sets"][name]:
            raise TaskError(f"the '{name}' problems were not asked in the same way in both files")
    box = open_box(names)
    sets = {name: summarise(name, files, judge_all(name, found, files, args.jobs, box))
            for name, found in loaded.items()}
    for name, found in sets.items():
        show(name, files, found)
    print(NOTES)
    if args.output:
        about = ("name", "machine", "server_command", "server", "users", "created")
        models = [{**{k: file.get(k) for k in about},
                   "answers_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                  for path, file in zip(args.files, files)]
        write_json(args.output, {"format": SCORES, "created": now(), "models": models, "sets": sets,
                                 **({"image": sandbox.IMAGE} if "code" in names else {}), "notes": NOTES})
    return 0


def check(args: argparse.Namespace) -> int:
    """The reference solutions take the same way as an answer of a model."""
    box = open_box(args.sets)
    failed = 0
    for name in args.sets:
        found = problems.load(problems.SETS[name], args.data)
        texts = {p["id"]: f"Answer: {p['result']}" if name == "maths" else
                 f"```python\n{p['question']}{p['reference']}\n```" for p in found}
        file = {"name": "reference",
                "answers": {name: {i: {"text": t, "finish_reason": "stop"} for i, t in texts.items()}}}
        outcomes = judge_all(name, found, [file], args.jobs, box)
        show(name, [file], summarise(name, [file], outcomes))
        for problem, (outcome,) in outcomes.items():
            if outcome != SOLVED:
                failed += 1
                print(f"{problem}: {outcome}", file=sys.stderr)
    return 1 if failed else 0


def set_names(text: str) -> list[str]:
    names = text.split(",")
    if unknown := set(names) - set(problems.SETS):
        raise argparse.ArgumentTypeError(f"no such set: {', '.join(sorted(unknown))}")
    return names


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(required=True, metavar="COMMAND")
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ulie-task-scores"

    def command(run, about, sets):
        c = commands.add_parser(run.__name__, help=about, description=about)
        c.set_defaults(run=run)
        c.add_argument("--sets", type=set_names, default=sets, help="maths, code or both: maths,code")
        c.add_argument("--data", type=Path, default=cache, help="folder of the downloaded problems")
        return c

    everything = list(problems.SETS)
    g = command(generate, "ask a running server and save its answers", everything)
    g.add_argument("--url", required=True, help="server address without /v1")
    g.add_argument("--name", required=True, help="name of the model in the report")
    g.add_argument("--output", required=True, type=Path, help="file for the answers; a stopped run goes on")
    g.add_argument("--server-command", required=True, help="how the server was started, and its version")
    g.add_argument("--machine", default="", help="label of the machine, never a host name")
    g.add_argument("--users", type=int, default=1,
                   help="questions at the same time. More than 1 can change answers: a GPU adds in another order")
    s = command(score, "score one file of answers, or compare two: the original first", None)
    s.add_argument("files", nargs="+", type=Path, metavar="ANSWERS")
    s.add_argument("--output", type=Path, help="file for the scores")
    c = command(check, "score the reference solutions, which must all pass", everything)
    for each in (s, c):
        each.add_argument("--jobs", type=int, default=2, help="containers at the same time")
    args = p.parse_args(argv)
    try:
        return args.run(args)
    except (TaskError, problems.DataError, sandbox.SandboxError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
