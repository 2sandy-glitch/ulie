# SPDX-License-Identifier: Apache-2.0
"""Runs code that a language model wrote, in a throw-away Docker container (T50).

The code is treated as hostile, and there is no other way to run it here: without a container that is
closed off, SandboxError. README.md says what each guard is for and what a container cannot stop.
"""

import dataclasses
import os
import re
import secrets
import subprocess
import tempfile
import threading
import time
from pathlib import Path

# The digest decides what runs. The tag only names it for people.
IMAGE = ("python:3.13.18-slim-trixie@"
         "sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f")
FLAGS = [
    "--network=none",
    "--read-only",
    "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=16m",
    "--ipc=none",
    "--user=65534:65534",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    f"--security-opt=seccomp={Path(__file__).with_name('seccomp.json')}",
    "--pids-limit=64",
    "--memory=256m",
    "--memory-swap=256m",  # memory and swap together, so no swap
    "--cpus=1",
    "--ulimit=core=1",  # 0 does not stop a host that pipes core dumps to a program, 1 does
    "--ulimit=msgqueue=0",
    "--log-driver=none",  # or all output would also go to a file of the host
]
OUTPUT_LIMIT = 1 << 20
_SIGKILL, _SIGXCPU = 9, 24  # Linux numbers, whatever the host is


class SandboxError(Exception):
    """The sandbox does not work here. It says nothing about an answer."""


class SandboxMissing(SandboxError):
    """Docker or the image is not on this machine."""


@dataclasses.dataclass(frozen=True)
class Verdict:
    passed: bool
    reason: str  # why not, for example "AssertionError in checks" or "time limit"
    seconds: float
    output: bytes  # written by the code: never show it without care


# Runs first in the container. The marked lines tell the host what happened; the mark is new each time,
# so an answer that prints "passed" does not pass. Code that looks for the mark in the memory of its own
# process could still fake a pass, but not get out.
_RUNNER = """\
import os, sys, traceback, types
mark, pieces = {mark!a}, {pieces!a}
def tell(event, write=os.write):
    write(1, f"\\n{{mark}} {{event}}\\n".encode())
leave = os._exit
tell("started")
module = sys.modules["answer"] = types.ModuleType("answer")
try:
    for name, source in pieces:
        exec(compile(source, name, "exec"), module.__dict__)
except BaseException as e:
    kind = "".join(c if c.isalnum() or c == "_" else "?" for c in type(e).__name__[:60])
    tell(f"failed {{kind}} in {{name}}")
    traceback.print_exc()
    leave(1)
tell("passed")
leave(0)
"""

_PROBE = """\
import os, re, socket

def limit(name):
    return re.search(rf"^Max {name} +(\\S+ +\\S+)", open("/proc/self/limits").read(), re.M)[1].split()

def cgroup(name):
    return [float(x.replace("max", "inf")) for x in open(f"/sys/fs/cgroup/{name}").read().split()]

def refused(action):
    try:
        action()
    except PermissionError:
        return True

status = dict(line.split(":", 1) for line in open("/proc/self/status"))
root, tmp = os.statvfs("/"), os.statvfs("/tmp")
tmp_flags = os.ST_NOEXEC | os.ST_NOSUID | os.ST_NODEV
quota, period = cgroup("cpu.max")
guards = {
    "no network": os.listdir("/sys/class/net") == ["lo"],
    "read-only files": root.f_flag & os.ST_RDONLY,
    "a small /tmp": tmp.f_blocks * tmp.f_frsize <= 16 << 20 and tmp.f_flag & tmp_flags == tmp_flags,
    "no shared memory": not os.path.exists("/dev/shm"),
    "an ordinary user": {*os.getresuid(), *os.getresgid(), *os.getgroups()} == {65534},
    "no capabilities": not any(int(status["Cap" + x], 16) for x in ("Inh", "Prm", "Eff", "Bnd", "Amb")),
    "no new privileges": int(status["NoNewPrivs"]) == 1,
    "the filter for system calls": refused(socket.socket),
    "the process limit": cgroup("pids.max")[0] <= 64,
    "the memory limit": cgroup("memory.max")[0] <= 256 << 20,
    "no swap": cgroup("memory.swap.max")[0] == 0,
    "one CPU": quota <= period,
    "the CPU time limit": "unlimited" not in limit("cpu time"),
    "no core dumps": limit("core file size") == ["1", "1"],
    "no message queues": limit("msgqueue size") == ["0", "0"],
}
missing = [name for name, holds in guards.items() if not holds]
assert not missing, missing
"""


class Sandbox:
    """cpu_s is what a slow answer gets on any machine; wall_s is only for one that sleeps."""

    def __init__(self, cpu_s: int = 10, wall_s: int = 60, docker: str = "docker"):
        self.cpu_s, self.wall_s, self.docker = cpu_s, wall_s, docker

    def prove(self) -> None:
        """Raises SandboxError unless a container starts here and is closed off as asked.

        It looks from inside, because Docker only warns when the host cannot enforce a limit.
        """
        try:
            image = subprocess.run([self.docker, "image", "inspect", IMAGE],
                                   capture_output=True, text=True)
        except OSError as e:
            raise SandboxMissing(f"Docker does not run here ({e}), and generated code runs only in a "
                                 "container") from e
        if "no such image" in image.stderr.lower():
            raise SandboxMissing(f"the image of the sandbox is not on this machine. Get it with\n"
                                 f"  docker pull {IMAGE}")
        if image.returncode != 0:
            raise SandboxMissing(f"Docker does not answer: {image.stderr.strip()}")
        verdict = self.run([("probe", _PROBE)])
        if not verdict.passed:
            raise SandboxError("the container is not closed off as asked:\n"
                               + verdict.output.decode("utf-8", "replace"))

    def run(self, pieces: list[tuple[str, str]]) -> Verdict:
        """Runs the (name, source) pieces one after the other in one module of a new container."""
        name, mark = f"ulie-task-{os.getpid()}-{secrets.token_hex(6)}", secrets.token_hex(16)
        command = [self.docker, "run", "--rm", "--interactive", "--pull=never", f"--name={name}", *FLAGS,
                   f"--ulimit=cpu={self.cpu_s}:{self.cpu_s + 1}", IMAGE,
                   "timeout", "-s", "KILL", str(self.wall_s), "python3", "-I", "-B", "-u", "-"]

        def kill():
            subprocess.run([self.docker, "kill", name], capture_output=True)

        start = time.monotonic()
        with tempfile.TemporaryFile() as program:  # goes in as standard input: nothing is mounted
            program.write(_RUNNER.format(mark=mark, pieces=pieces).encode("ascii"))
            program.seek(0)
            client = subprocess.Popen(command, stdin=program, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT)
        late = threading.Timer(self.wall_s + 60, kill)  # the container ends itself; this is the spare
        late.start()
        output, ended = bytearray(), False
        try:
            while len(output) <= OUTPUT_LIMIT and not ended:
                chunk = client.stdout.read1(1 << 16)
                output += chunk
                ended = not chunk
        finally:
            late.cancel()
            client.stdout.close()  # first: Docker cannot end a container while its output has to wait
            if not ended:
                kill()
            code = client.wait()
        seconds = time.monotonic() - start
        events = re.findall(rf"^{mark} (.*)$".encode(), output, re.MULTILINE)
        if not events:
            raise SandboxError("the container did not start: " + output.decode("utf-8", "replace").strip())
        passed = events[-1] == b"passed" and code == 0
        reason = self._reason(events[-1].decode("ascii", "replace"), len(output), code, seconds)
        return Verdict(passed, "" if passed else reason, seconds, bytes(output))

    def _reason(self, event: str, size: int, code: int, seconds: float) -> str:
        if event.startswith("failed "):
            return re.sub(r"[^\w? ]", "?", event.removeprefix("failed "), flags=re.ASCII)[:100]
        if size > OUTPUT_LIMIT:
            return "output limit"
        # A kill before either time limit can have passed comes from the memory limit.
        if code == 128 + _SIGXCPU or code == 128 + _SIGKILL and seconds >= min(self.cpu_s, self.wall_s):
            return "time limit"
        if code == 128 + _SIGKILL:
            return "memory limit"
        return f"crash (signal {code - 128})" if code > 128 else "ended before the checks"
