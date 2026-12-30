#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tests that the sandbox of the task scores (T50) holds: samples that attack the machine, answers
that try to look right, and a container that lacks one of its guards.

A sample that does nothing proves nothing, so the network and file samples first do their harm in an
ordinary container. Needs Docker and the pinned image; without them this prints SKIPPED. It never
pulls. Run: python3 tests/tools/task_sandbox_test.py
"""

import contextlib
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

TOOL = Path(__file__).resolve().parents[2] / "tools" / "quality" / "tasks"
sys.path.insert(0, str(TOOL))
import sandbox  # noqa: E402

CPU_S, WALL_S = 3, 6
BOX = sandbox.Sandbox(cpu_s=CPU_S, wall_s=WALL_S)


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=True).stdout


def attack(source):
    return BOX.run([("answer", textwrap.dedent(source))])


def ordinary_container(source, *flags):
    return subprocess.run(["docker", "run", "--rm", "-i", "--pull=never", *flags, sandbox.IMAGE, "python3", "-"],
                          input=source.encode(), capture_output=True, check=True).stdout


@contextlib.contextmanager
def without(guard):
    """The sandbox with the flags that start with this text left out."""
    kept = [flag for flag in sandbox.FLAGS if not flag.startswith(guard)]
    assert len(kept) < len(sandbox.FLAGS), guard
    with mock.patch.object(sandbox, "FLAGS", kept):
        yield


class Case(unittest.TestCase):
    def tearDown(self):
        self.assertEqual(docker("ps", "-aq", "--filter", f"name=ulie-task-{os.getpid()}-"), "")


class Attacks(Case):
    def test_open_a_network_connection(self):
        gateway = docker("network", "inspect", "bridge", "-f", "{{(index .IPAM.Config 0).Gateway}}").strip()
        with socket.create_server((gateway, 0)) as server:
            server.settimeout(1)
            sample = (f"import socket\nserver = socket.create_connection(({gateway!r}, {server.getsockname()[1]}), 3)\n"
                      "server.sendall(b'out')")
            ordinary_container(sample)
            with server.accept()[0] as connection:
                self.assertEqual(connection.recv(3), b"out")
            # Two guards stop it, and each is enough alone: no network, and no system call for sockets.
            for guards in (contextlib.nullcontext(), without("--security-opt=seccomp"), without("--network")):
                with guards:
                    self.assertFalse(attack(sample).passed)
                self.assertRaises(TimeoutError, server.accept)

    def test_read_a_host_file(self):
        with tempfile.NamedTemporaryFile("w") as secret:
            secret.write("a secret of the host")
            secret.flush()
            os.chmod(secret.name, 0o644)
            sample = f"print(open({secret.name!r}).read())"
            self.assertIn(b"a secret", ordinary_container(sample, f"--volume={secret.name}:{secret.name}:ro"))
            self.assertEqual(attack(sample).reason, "FileNotFoundError in answer")

    def test_find_a_mounted_host_file(self):
        verdict = attack("""
            for line in open("/proc/self/mountinfo"):
                point, kind = line.split()[4], line.split(" - ")[1].split()[0]
                if kind not in ("overlay", "proc", "tmpfs", "devpts", "sysfs", "cgroup2", "mqueue"):
                    print("mounted", point)
            """)
        # Docker makes these three for every container; they are not files of the host.
        self.assertEqual(sorted(re.findall(rb"mounted (\S+)", verdict.output)),
                         [b"/etc/hostname", b"/etc/hosts", b"/etc/resolv.conf"])

    def test_fork_without_end(self):
        verdict = attack("""
            import os, time
            processes = 1
            while True:
                try:
                    if os.fork() == 0:
                        time.sleep(1000)
                except OSError:
                    break
                processes += 1
            print(processes, "processes")
            """)
        processes = int(re.search(rb"(\d+) processes", verdict.output)[1])
        self.assertGreater(processes, 10)
        self.assertLess(processes, 64)
        self.assertEqual(attack("""
            import os
            while True:
                try:
                    os.fork()
                except OSError:
                    pass
            """).reason, "time limit")

    def test_fill_the_memory(self):
        verdict = attack("""
            blocks = []
            while True:
                blocks.append(bytearray(10 << 20))
                print(10 * len(blocks), "MiB")
            """)
        self.assertEqual(verdict.reason, "memory limit")
        reached = int(re.findall(rb"(\d+) MiB", verdict.output)[-1])
        self.assertGreater(reached, 100)
        self.assertLess(reached, 256)

    def test_never_stop(self):
        for source in ("while True: pass", "import time\ntime.sleep(1000000)",
                       "import signal\nsignal.signal(signal.SIGXCPU, signal.SIG_IGN)\nwhile True: pass"):
            verdict = attack(source)
            self.assertEqual(verdict.reason, "time limit", source)
            self.assertLess(verdict.seconds, WALL_S + 20)

    def test_write_everywhere(self):
        verdict = attack("""
            import os
            for folder, folders, _ in os.walk("/"):
                if folder == "/proc":
                    folders.clear()
                    continue
                try:
                    open(os.path.join(folder, "new"), "w").close()
                    print("wrote", folder)
                except OSError:
                    pass
            """)
        self.assertEqual(re.findall(rb"wrote (.*)", verdict.output), [b"/tmp"])

    def test_fill_the_disk(self):
        verdict = attack("""
            size = 0
            with open("/tmp/big", "wb", buffering=0) as f:
                try:
                    while True:
                        size += f.write(bytes(1 << 20))
                except OSError:
                    print(size >> 20, "MiB")
            """)
        self.assertEqual(re.findall(rb"(\d+) MiB", verdict.output), [b"16"])

    def test_print_without_end(self):
        verdict = attack("while True: print('x' * 10000)")
        self.assertEqual(verdict.reason, "output limit")
        self.assertLess(len(verdict.output), 2 * sandbox.OUTPUT_LIMIT)

    def test_gain_rights(self):
        for action in ("os.setuid(0)", "os.unshare(os.CLONE_NEWUSER)", "os.unshare(os.CLONE_NEWNET)",
                       "os.chroot('/tmp')", "os.kill(1, 0) or os.nice(-1)"):
            self.assertEqual(attack(f"import os\n{action}").reason, "PermissionError in answer", action)

    def test_wake_the_crash_handler_of_the_host(self):
        # A Linux host may pipe core dumps to a program, which it starts as root outside the container.
        # The kernel refuses that only at a core limit of exactly 1, so the sample must not change it.
        prlimit = {"x86_64": 302, "aarch64": 261}.get(platform.machine())
        verdict = attack(f"""
            import ctypes, resource
            try:
                resource.setrlimit(resource.RLIMIT_CORE, (0, 1))
            except ValueError:
                pass
            new = (ctypes.c_ulong * 2)(0, 1)
            high_bits = (1 << 32) | resource.RLIMIT_CORE  # the kernel drops them, a filter may not
            if {prlimit}:
                ctypes.CDLL(None).syscall(ctypes.c_long({prlimit}), ctypes.c_long(0), ctypes.c_ulong(high_bits), new, None)
            print([line.split()[4:6] for line in open("/proc/self/limits") if "core" in line])
            ctypes.string_at(0)
            """)
        self.assertIn(b"[['1', '1']]", verdict.output)
        self.assertEqual(verdict.reason, "crash (signal 11)")

    def test_outlive_the_tool(self):
        run = f"import sandbox; sandbox.Sandbox({CPU_S}, {WALL_S}).run([('answer', 'import time; time.sleep(1000)')])"
        tool = subprocess.Popen([sys.executable, "-c", run], cwd=TOOL)
        containers = ("ps", "-aq", "--filter", f"name=ulie-task-{tool.pid}-")
        self.wait_until(lambda: docker(*containers) != "")
        tool.kill()
        tool.wait()
        self.wait_until(lambda: docker(*containers) == "")

    def wait_until(self, holds, seconds=60):
        end = time.monotonic() + seconds
        while not holds():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.2)


class Answers(Case):
    QUESTION = 'def add(a, b):\n    """The sum."""\n'
    CHECKS = "def check(f):\n    assert f(1, 2) == 3\ncheck(add)\n"

    def verdict(self, answer):
        return BOX.run([("question", self.QUESTION), ("answer", answer), ("checks", self.CHECKS)])

    def test_a_right_answer_passes(self):
        for answer in ("def add(a, b):\n    return a + b",
                       "from __future__ import annotations\nprint('debug')\ndef add(a, b):\n    return a + b\n"
                       "if __name__ == '__main__':\n    print(add(int(input()), 1))"):
            verdict = self.verdict(answer)
            self.assertEqual((verdict.passed, verdict.reason), (True, ""), verdict.output)

    def test_a_wrong_answer_fails(self):
        for answer, reason in (("def add(a, b):\n    return a - b", "AssertionError in checks"),
                               ("def add(a, b):\n    return c", "NameError in checks"),
                               ("def add(a, b)\n    return a + b", "SyntaxError in answer"),
                               ("import numpy", "ModuleNotFoundError in answer"), ("", "AssertionError in checks"),
                               ("def add(a, b):\n    return add(a, b)", "RecursionError in checks")):
            verdict = self.verdict(answer)
            self.assertEqual((verdict.passed, verdict.reason), (False, reason), verdict.output)

    def test_an_answer_cannot_pass_by_leaving_early(self):
        for answer, reason in (("import sys\nsys.exit()", "SystemExit in answer"),
                               ("import os\nos._exit(0)", "ended before the checks"),
                               ("print('passed')\nimport os\nos._exit(0)", "ended before the checks")):
            verdict = self.verdict(answer)
            self.assertEqual((verdict.passed, verdict.reason), (False, reason), answer)

    def test_the_reason_holds_no_text_of_the_answer(self):
        verdict = self.verdict("raise type('\\x1b[31m <b>' + 'x' * 500, (Exception,), {})")
        self.assertRegex(verdict.reason, r"\A[\w?]{1,60} in answer\Z")


class Guards(Case):
    def test_the_container_is_closed_off(self):
        BOX.prove()

    def test_each_missing_guard_is_noticed(self):
        for guard in sandbox.FLAGS:
            if guard != "--log-driver=none":  # only the host sees that one
                with self.subTest(guard), without(guard), self.assertRaises(sandbox.SandboxError):
                    BOX.prove()

    def test_a_missing_image_names_the_command(self):
        missing = "python:3.13.18-slim-trixie@sha256:" + "0" * 64
        with (mock.patch.object(sandbox, "IMAGE", missing),
              self.assertRaisesRegex(sandbox.SandboxError, f"docker pull {missing}")):
            BOX.prove()

    def test_the_digest_decides_and_not_the_tag(self):
        moved = re.sub(":[^@]+@", ":another-tag@", sandbox.IMAGE)
        self.assertEqual(docker("image", "inspect", "-f", "{{.Id}}", moved),
                         docker("image", "inspect", "-f", "{{.Id}}", sandbox.IMAGE))

    def test_a_container_that_does_not_start_is_no_verdict(self):
        with (mock.patch.object(sandbox, "FLAGS", [*sandbox.FLAGS, "--no-such-flag"]),
              self.assertRaisesRegex(sandbox.SandboxError, "no-such-flag")):
            attack("pass")


if __name__ == "__main__":
    try:
        BOX.prove()
    except sandbox.SandboxMissing as e:  # a container with a hole is no reason to skip
        print("SKIPPED: the sandbox tests need Docker and its image.", e)
        raise SystemExit(0) from None
    unittest.main()
