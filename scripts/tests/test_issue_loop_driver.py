"""Offline tests for `scripts/issue_loop.sh` itself, with stub `gh`, `claude`, `df`, `cat`,
`date`, `sleep`, `ps` and `terminal-notifier`, and for its directory check,
`scripts/issue_loop_private_dir.py`.

The queue helper's own tests cannot see what the driver does with its answer:
the first version of the ranked queue had a helper that failed correctly and a
driver that discarded the failure and reported "queue empty — done", exit 0.
These run the real driver with a `gh` that answers from a mode variable and a
`claude` that records its invocation instead of starting an agent, and pin
the contracts an unattended run depends on: an error is not an empty queue,
an agent is never launched with a partial prompt or onto a build dir below
the disk floor or that cannot be measured, a build dir is exported only when
it is absolute and the directory it requires exists, and what the agent is
told (the ranking note, the absolute halt command, the repository rules)
arrives, a private security finding or SECURITY-FIX line is reported and
not lost, every stop raises a notification with its reason, a signal stops
the agent's process group, a log dir another user could write, replace or
reach through an ACL is refused, and a `claude` that cannot be executed is
not an attempt.
"""

import errno
import importlib.util
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
import unittest.mock
from pathlib import Path

DRIVER = Path(__file__).resolve().parents[1] / "issue_loop.sh"

GH_STUB = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    args="$*"
    case "$1 $2" in
      "api user") [[ "$STUB_GH_MODE" == noauth ]] && exit 1; echo stub-user ;;
      "label create"|"issue edit"|"issue comment") echo "$args" >> "$(dirname "$0")/gh_writes"; exit 0 ;;
      "issue view")
        case "$STUB_GH_MODE" in
          fail) echo "HTTP 502: Bad Gateway" >&2; exit 1 ;;
          closed) state=CLOSED ;;
          *) state=OPEN ;;
        esac
        if [[ "$args" == *"--jq .state"* ]]; then echo "$state"
        elif [[ "$args" == *"--jq"* ]]; then echo false
        else echo "{\\"state\\":\\"$state\\",\\"labels\\":[],\\"url\\":\\"https://github.com/o/r/issues/$3\\"}"
        fi ;;
      "pr list") [[ "$args" == *"--state merged"* ]] && echo 0 ;;
      *) echo "stub gh: unexpected: $args" >&2; exit 1 ;;
    esac
    """
)

CLAUDE_STUB = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    dir="$(dirname "$0")"
    echo "CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-unset}" >> "$dir/invocations"
    printf '%s' "$2" > "$dir/prompt.txt"
    echo $$ > "$dir/agent.pid"
    # Long enough for a test to signal the loop while an agent runs; exec, so
    # the recorded pid is the process that must be stopped.
    [[ -n "${STUB_CLAUDE_SLEEP:-}" ]] && exec sleep "$STUB_CLAUDE_SLEEP"
    # An agent that ignores SIGTERM, which the driver must still stop.
    if [[ -n "${STUB_CLAUDE_IGNORE_TERM:-}" ]]; then
      trap '' TERM
      exec sleep 60
    fi
    # An agent that starts a worker (a build, a gh call) and waits on it. The
    # worker records a SIGTERM, which lets a build clean up before it ends.
    if [[ -n "${STUB_CLAUDE_WORKER:-}" ]]; then
      ( trap 'echo term > "$dir/worker.term"; exit 0' TERM; sleep 30 & wait ) &
      echo $! > "$dir/worker.pid"
      wait
    fi
    # A run that records a private finding, as the prompt tells an agent to.
    [[ -n "${STUB_CLAUDE_FINDING:-}" ]] && echo "${STUB_CLAUDE_FINDING_TEXT:-finding}" > "$STUB_CLAUDE_FINDING"
    printf '{"is_error":false,"result":"%s"}\\n' "${STUB_CLAUDE_RESULT:-stub}"
    exit "${STUB_CLAUDE_EXIT:-0}"
    """
)

# Named like the real notifier, first on PATH, so no test raises a real
# desktop notification; records one line per call.
NOTIFIER_STUB = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    echo "$*" >> "$(dirname "$0")/notifications"
    """
)


# Like df, fails on a path that does not exist. Reports 0 GiB free for exactly
# STUB_DF_LOW, fails for exactly STUB_DF_FAIL, and defers to the real df for
# every other path, so a test can tell which directory the driver measured.
DF_STUB = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    path="${!#}"
    [[ -e "$path" ]] || { echo "df: $path: No such file or directory" >&2; exit 1; }
    if [[ "$path" == "${STUB_DF_FAIL:-//none}" ]]; then exit 1; fi
    if [[ "$path" == "${STUB_DF_LOW:-//none}" ]]; then
      printf 'Filesystem 1024-blocks Used Available Capacity Mounted\\nstub 100 100 0 100%% /\\n'
      exit 0
    fi
    exec /bin/df "$@"
    """
)

# date with a fixed run-log stamp when STUB_DATE_STAMP is set, so a test can
# plant the exact name the driver will try first.
DATE_STUB = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    if [[ -n "${STUB_DATE_STAMP:-}" && "$1" == "+%Y%m%d-%H%M%S" ]]; then
      echo "$STUB_DATE_STAMP"
      exit 0
    fi
    exec /bin/date "$@"
    """
)

# sleep that marks a long (idle) sleep as started, so a test can signal the
# driver while it is really idle.
SLEEP_STUB = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    if [[ "${1%%.*}" -ge 60 ]]; then : > "$(dirname "$0")/idle.started"; fi
    exec /bin/sleep "$@"
    """
)

# ps that always fails, as in a sandbox that denies it, when STUB_PS_FAIL is set.
PS_STUB = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    [[ -n "${STUB_PS_FAIL:-}" ]] && exit 1
    exec /bin/ps "$@"
    """
)

# cat that fails when it reads stdin (the heredoc parts of the prompt) and
# behaves normally when given files, when STUB_CAT_FAIL_STDIN is set.
CAT_STUB = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    if [[ -n "${STUB_CAT_FAIL_STDIN:-}" && $# -eq 0 ]]; then exit 1; fi
    exec /bin/cat "$@"
    """
)


def load_private_dir_module():
    path = Path(__file__).resolve().parent.parent / "issue_loop_private_dir.py"
    spec = importlib.util.spec_from_file_location("issue_loop_private_dir", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeAclLibc:
    """Stands in for libSystem's ACL calls: acl_get_link_np returns NULL (with
    `failure` as errno) or an ACL holding `tags`."""

    class Cell:
        def __init__(self, value=None):
            self.value = value

    def __init__(self, failure=None, tags=()):
        self.failure, self.tags, self.freed = failure, list(tags), False

    def new_pointer(self):
        return self.Cell()

    def new_int(self):
        return self.Cell(0)

    def by_reference(self, cell):
        return cell

    def acl_get_link_np(self, path, kind):
        return None if self.failure is not None else 1

    def acl_get_entry(self, acl, which, entry):
        index = 0 if which == 0 else entry.value + 1
        if index >= len(self.tags):
            return -1
        entry.value = index
        return 0

    def acl_get_tag_type(self, entry, tag):
        tag.value = self.tags[entry.value]
        return 0

    def acl_free(self, acl):
        self.freed = True


class PrivateDirCheckTest(unittest.TestCase):
    """The ACL half of guarantee 2, which needs another account or a broken
    file system to drive end to end."""

    def setUp(self):
        self.module = load_private_dir_module()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name).resolve() / "logs"
        self.dir.mkdir(mode=0o700)

    def tearDown(self):
        self.tmp.cleanup()

    def darwin(self, **fake):
        libc = FakeAclLibc(**fake)
        return self.module.darwin_acl_entries(
            str(self.dir), libc=libc, get_errno=lambda: libc.failure
        ), libc

    def test_an_absent_acl_is_none_and_an_unreadable_one_is_an_error(self):
        self.assertEqual(self.darwin(failure=errno.ENOENT)[0], (0, 0))
        for failure in (errno.EACCES, errno.EPERM, errno.EIO):
            with self.subTest(failure=errno.errorcode[failure]):
                with self.assertRaises(OSError):
                    self.darwin(failure=failure)

    def test_deny_entries_allow_nothing(self):
        (counts, libc) = self.darwin(tags=[2, 2])
        self.assertEqual(counts, (2, 0))
        self.assertTrue(libc.freed)
        self.assertEqual(self.darwin(tags=[2, 1])[0], (2, 1))

    def test_an_acl_that_cannot_be_read_refuses_the_directory_and_its_ancestors(self):
        def unreadable(path):
            raise OSError(errno.EACCES, os.strerror(errno.EACCES))

        for kind in ("private", "tree"):
            reason = self.module.problem(kind, str(self.dir), acl_entries=unreadable)
            self.assertIn("cannot be inspected", reason)
        target = str(self.dir)

        def only_ancestors_unreadable(path):
            if path == target:
                return 0, 0
            raise OSError(errno.EACCES, os.strerror(errno.EACCES))

        reason = self.module.problem("tree", target, acl_entries=only_ancestors_unreadable)
        self.assertIn("which cannot be inspected", reason)
        self.assertEqual(self.module.problem("tree", target, acl_entries=lambda path: (0, 0)), None)

    def test_linux_counts_each_acl_attribute_and_refuses_read_errors(self):
        def getxattr_with(present, failing=None):
            def getxattr(path, name, follow_symlinks):
                if name == failing:
                    raise OSError(errno.EACCES, "denied")
                if name in present:
                    return b"acl"
                raise OSError(errno.ENODATA, "no data")
            return getxattr

        entries = self.module.linux_acl_entries
        self.assertEqual(entries("d", getxattr=getxattr_with(set())), (0, 0))
        self.assertEqual(entries("d", getxattr=getxattr_with({"system.nfs4_acl"})), (1, 1))
        with self.assertRaises(OSError):
            entries("d", getxattr=getxattr_with(set(), failing="system.posix_acl_default"))

    def test_an_unsupported_platform_refuses(self):
        with unittest.mock.patch.object(self.module.sys, "platform", "freebsd14"):
            with self.assertRaises(OSError):
                self.module.platform_acl_entries(str(self.dir))
            for kind in ("private", "tree"):
                self.assertIn("cannot be inspected", self.module.problem(kind, str(self.dir)))

    def test_an_ancestor_reached_through_a_symlink_is_judged_where_it_is(self):
        shared = self.dir.parent / "shared"
        (shared / "logs").mkdir(parents=True)
        (shared / "logs").chmod(0o700)
        shared.chmod(0o777)  # not sticky
        link = self.dir.parent / "link"
        link.symlink_to(shared)
        try:
            reason = self.module.problem("tree", str(link / "logs"), acl_entries=lambda path: (0, 0))
            self.assertIn("which other users can write", reason or "")
        finally:
            shared.chmod(0o700)

    def test_a_relative_path_is_walked_from_where_it_is(self):
        previous = os.getcwd()
        os.chdir(self.dir.parent)
        try:
            relative = self.module.problem("tree", "logs", acl_entries=lambda path: (0, 0))
            absolute = self.module.problem("tree", str(self.dir), acl_entries=lambda path: (0, 0))
        finally:
            os.chdir(previous)
        self.assertEqual(relative, absolute)


class DriverTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        # Physical, as the driver resolves its log dir (`/var` is a link on macOS).
        self.root = Path(self.tmp.name).resolve()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        for name, body in (
            ("gh", GH_STUB), ("claude", CLAUDE_STUB), ("df", DF_STUB), ("cat", CAT_STUB),
            ("terminal-notifier", NOTIFIER_STUB), ("date", DATE_STUB),
            ("sleep", SLEEP_STUB), ("ps", PS_STUB),
        ):
            # A stub without a shebang is not run as a stub: a launcher that
            # gets ENOEXEC may go on to the next `claude` on PATH, a real
            # agent. That happened once (an escape broke this dedent).
            self.assertTrue(body.startswith("#!"), f"stub {name} does not start with a shebang")
            path = self.bin / name
            path.write_text(body)
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
        # Right after the stubs on PATH: anything that searches past the stub
        # `claude` finds this one, which fails loudly, never a real agent.
        self.failsafe = self.root / "failsafe"
        self.failsafe.mkdir()
        guard = self.failsafe / "claude"
        guard.write_text("#!/bin/sh\necho 'test reached past the claude stub' >&2\nexit 97\n")
        guard.chmod(0o755)
        # A space in the log dir checks that the halt command is quoted.
        self.log_dir = self.root / "loop logs"
        self.queue = self.root / "QUEUE"
        self.queue.write_text("# ranked\n#716 progressive output() panics on a corrupt frame\n")

    def tearDown(self):
        self.tmp.cleanup()

    def run_driver(
        self, *args: str, mode: str = "open", umask: int = 0o022, **extra_env: str
    ) -> subprocess.CompletedProcess:
        env = dict(os.environ, PATH=f"{self.bin}:{self.failsafe}:{os.environ['PATH']}", STUB_GH_MODE=mode)
        env.pop("CARGO_TARGET_DIR", None)
        # The caller's own notifier would receive test alerts and bypass the stub.
        env.pop("ISSUE_LOOP_NOTIFIER", None)
        env.update(extra_env)
        return subprocess.run(
            ["bash", str(DRIVER), "--queue-file", str(self.queue), "--log-dir", str(self.log_dir),
             "--min-free-gb", "0", *args],
            capture_output=True, text=True, env=env, timeout=120,
            preexec_fn=lambda: os.umask(umask),
        )

    def invocations(self) -> list:
        path = self.bin / "invocations"
        return path.read_text().splitlines() if path.exists() else []

    def notifications(self) -> list:
        path = self.bin / "notifications"
        return path.read_text().splitlines() if path.exists() else []

    def test_the_agent_is_told_where_to_record_a_private_finding(self):
        result = self.run_driver("--max-issues", "1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        prompt = (self.bin / "prompt.txt").read_text()
        line = next(l for l in prompt.splitlines() if "report a vulnerability privately" in l)
        # The path is shell-quoted (the log dir has a space); check what it
        # names from another directory, not how it is spelled.
        quoted = line.split("in the directory ", 1)[1].split(" (owner-only", 1)[0]
        named = subprocess.run(["bash", "-c", f"cd {quoted} && pwd -P"], cwd="/", capture_output=True, text=True)
        self.assertEqual(named.returncode, 0, named.stderr)
        self.assertEqual(named.stdout.strip(), str((self.log_dir / "security").resolve()))
        self.assertIn("A vulnerability stays private", prompt)  # from issue_loop_prompt.md

    def test_a_new_private_finding_is_reported_and_notified(self):
        finding = self.log_dir / "security" / "2026-12-04-raw-data.md"
        result = self.run_driver("--max-issues", "1", STUB_CLAUDE_FINDING=str(finding))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(f"issue #716: private security finding recorded — {finding}", result.stdout)
        self.assertTrue(any("security finding (issue #716)" in n for n in self.notifications()), self.notifications())

    def test_a_finding_is_announced_once_across_runs(self):
        finding = self.log_dir / "security" / "2026-12-04-raw-data.md"
        self.run_driver("--max-issues", "1", STUB_CLAUDE_FINDING=str(finding))
        (self.bin / "notifications").unlink()
        result = self.run_driver("--max-issues", "1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("private security finding", result.stdout)
        self.assertFalse(any("security finding" in n for n in self.notifications()), self.notifications())

    def test_a_finding_left_by_an_interrupted_run_is_announced_at_the_next_start(self):
        # The agent wrote it, then the driver died before announcing it.
        left = self.log_dir / "security" / "left-behind.md"
        left.parent.mkdir(parents=True)
        left.write_text("unannounced\n")
        result = self.run_driver("--once", mode="closed")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(f"an earlier run: private security finding recorded — {left}", result.stdout)
        self.assertTrue(any("left-behind.md" in n for n in self.notifications()), self.notifications())

    def test_the_findings_dir_is_readable_only_by_its_owner(self):
        (self.log_dir / "security").mkdir(parents=True)
        (self.log_dir / "security").chmod(0o755)
        self.run_driver("--once", mode="closed")
        self.assertEqual(stat.S_IMODE((self.log_dir / "security").stat().st_mode), 0o700)

    def test_a_sentence_that_mentions_the_marker_is_not_a_security_fix(self):
        result = self.run_driver(
            "--max-issues", "1", STUB_CLAUDE_RESULT="No SECURITY-FIX: line is needed here."
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("draft advisory is due", result.stdout)
        self.assertFalse(any("security fix" in n for n in self.notifications()), self.notifications())

    def test_a_security_fix_line_is_reported_and_notified(self):
        # The result is a JSON string, so the agent's newline arrives as "\n".
        result = self.run_driver(
            "--max-issues", "1", STUB_CLAUDE_RESULT="merged.\\nSECURITY-FIX: #716 P4-291\\nbye"
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("issue #716: SECURITY-FIX: #716 P4-291 — a draft advisory is due.", result.stdout)
        self.assertTrue(any("security fix (#716)" in n for n in self.notifications()), self.notifications())

    def test_every_stop_raises_a_notification_with_its_reason(self):
        cases = {
            "queue empty — done": dict(args=("--once",), mode="closed"),
            "could not pick an issue": dict(args=("--once",), mode="fail"),
            "--max-issues 1 reached": dict(args=("--max-issues", "1"), mode="open"),
        }
        for reason, case in cases.items():
            with self.subTest(reason=reason):
                (self.bin / "notifications").unlink(missing_ok=True)
                self.run_driver(*case["args"], mode=case["mode"])
                stops = [n for n in self.notifications() if "loop stopped" in n]
                self.assertEqual(len(stops), 1, self.notifications())
                self.assertIn(reason, stops[0])
        (self.bin / "notifications").unlink(missing_ok=True)
        (self.bin / "invocations").unlink(missing_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.log_dir / "STOP").touch()
        self.run_driver("--max-issues", "1")
        self.assertEqual(self.invocations(), [])
        self.assertTrue(any("halted by the STOP file" in n for n in self.notifications()), self.notifications())

    def test_a_failed_startup_check_raises_a_notification(self):
        result = self.run_driver("--once", mode="noauth")
        self.assertNotEqual(result.returncode, 0)
        stops = [n for n in self.notifications() if "loop stopped" in n]
        self.assertEqual(len(stops), 1, self.notifications())
        self.assertIn("gh is not authenticated", stops[0])

    def start_driver(self, *args: str, capture: bool = False, **extra_env: str) -> subprocess.Popen:
        env = dict(os.environ, PATH=f"{self.bin}:{self.failsafe}:{os.environ['PATH']}", STUB_GH_MODE="open", **extra_env)
        env.pop("CARGO_TARGET_DIR", None)
        env.pop("ISSUE_LOOP_NOTIFIER", None)
        return subprocess.Popen(
            ["bash", str(DRIVER), "--queue-file", str(self.queue), "--log-dir", str(self.log_dir),
             "--min-free-gb", "0", *args],
            stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
            stderr=subprocess.PIPE if capture else subprocess.DEVNULL,
            env=env, start_new_session=True,
        )

    def wait_for_agent(self) -> int:
        pid_file = self.bin / "agent.pid"
        deadline = time.monotonic() + 60
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertTrue(pid_file.exists(), "the agent never started")
        time.sleep(0.3)  # let the stub reach its exec
        return int(pid_file.read_text())

    def assert_stopped_by(self, signal_name: str):
        stops = [n for n in self.notifications() if "loop stopped" in n]
        self.assertEqual(len(stops), 1, self.notifications())
        self.assertIn(f"interrupted by {signal_name}", stops[0])

    def test_ctrl_c_on_the_process_group_raises_a_notification(self):
        driver = self.start_driver("--max-issues", "1", STUB_CLAUDE_SLEEP="30")
        try:
            self.wait_for_agent()
            os.killpg(driver.pid, signal.SIGINT)
            self.assertEqual(driver.wait(timeout=30), 130)
        finally:
            if driver.poll() is None:
                os.killpg(driver.pid, signal.SIGKILL)
        self.assert_stopped_by("SIGINT")

    def test_a_signal_to_the_driver_alone_stops_it_and_its_agent_promptly(self):
        # A supervisor signals the driver's pid, not its process group. Bash
        # would defer the trap until a foreground agent (or an hour's sleep)
        # finished.
        driver = self.start_driver("--max-issues", "1", STUB_CLAUDE_SLEEP="30")
        try:
            agent = self.wait_for_agent()
            os.kill(driver.pid, signal.SIGTERM)
            self.assertEqual(driver.wait(timeout=10), 143)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                try:
                    os.kill(agent, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                self.fail("the agent outlived the driver")
        finally:
            if driver.poll() is None:
                os.killpg(driver.pid, signal.SIGKILL)
        self.assert_stopped_by("SIGTERM")

    def assert_gone(self, pid: int, what: str):
        # Gone, or a zombie: under an init that reaps orphans slowly the
        # stopped worker can linger as one, and `kill(pid, 0)` still succeeds.
        # Only a successful ps lookup can tell a zombie from a live process.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            try:
                lookup = subprocess.run(
                    ["/bin/ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
                )
                if lookup.returncode == 0 and lookup.stdout.strip().startswith("Z"):
                    return
            except OSError:
                pass
            time.sleep(0.1)
        self.fail(f"{what} outlived the driver")

    def test_a_hangup_stops_the_agent_too(self):
        # A closed terminal sends SIGHUP to the driver's process group; the
        # agent, in its own session, does not get it.
        driver = self.start_driver("--max-issues", "1", STUB_CLAUDE_SLEEP="30")
        try:
            agent = self.wait_for_agent()
            os.killpg(driver.pid, signal.SIGHUP)
            self.assertEqual(driver.wait(timeout=20), 129)
            self.assert_gone(agent, "the agent")
        finally:
            if driver.poll() is None:
                os.killpg(driver.pid, signal.SIGKILL)
        self.assert_stopped_by("SIGHUP")

    def test_a_stopped_idle_driver_releases_its_output_at_once(self):
        # Idle: an empty queue, so the driver sleeps. A supervisor reading
        # its output waits for EOF, which a leftover timer holding the pipe
        # (the watchdog this replaced) delayed by 10 s.
        self.queue.write_text("# nothing ranked\n")
        driver = self.start_driver(capture=True)
        try:
            started_file = self.bin / "idle.started"
            deadline = time.monotonic() + 30
            while not started_file.exists() and time.monotonic() < deadline:
                time.sleep(0.1)
            self.assertTrue(started_file.exists(), "the driver never went idle")
            time.sleep(0.3)  # from the stub's mark to its exec
            started = time.monotonic()
            os.kill(driver.pid, signal.SIGTERM)
            driver.communicate(timeout=8)
            self.assertLess(time.monotonic() - started, 5)
            self.assertEqual(driver.returncode, 143)
        finally:
            if driver.poll() is None:
                os.killpg(driver.pid, signal.SIGKILL)
        self.assert_stopped_by("SIGTERM")

    def test_an_agent_that_ignores_sigterm_is_killed_even_without_ps(self):
        # Where ps is missing or denied, the 10 s deadline must still hold.
        driver = self.start_driver(
            "--max-issues", "1", STUB_CLAUDE_IGNORE_TERM="1", STUB_PS_FAIL="1"
        )
        try:
            agent = self.wait_for_agent()
            os.kill(driver.pid, signal.SIGTERM)
            self.assertEqual(driver.wait(timeout=30), 143)
            self.assert_gone(agent, "an agent ignoring SIGTERM")
        finally:
            if driver.poll() is None:
                os.killpg(driver.pid, signal.SIGKILL)
        self.assert_stopped_by("SIGTERM")

    def test_a_signal_to_the_driver_stops_what_the_agent_started(self):
        driver = self.start_driver("--max-issues", "1", STUB_CLAUDE_WORKER="1")
        worker_file = self.bin / "worker.pid"
        try:
            self.wait_for_agent()
            deadline = time.monotonic() + 30
            while not worker_file.exists() and time.monotonic() < deadline:
                time.sleep(0.1)
            worker = int(worker_file.read_text())
            os.kill(driver.pid, signal.SIGTERM)
            self.assertEqual(driver.wait(timeout=20), 143)
            self.assert_gone(worker, "the agent's worker")
            # Stopped with SIGTERM first, not only the final SIGKILL.
            self.assertTrue((self.bin / "worker.term").exists(), "the worker got no SIGTERM")
        finally:
            if driver.poll() is None:
                os.killpg(driver.pid, signal.SIGKILL)
        self.assert_stopped_by("SIGTERM")

    def test_a_claude_that_cannot_start_stops_the_loop_without_an_attempt(self):
        # An indented shebang: execv fails with ENOEXEC. Nothing ran, so the
        # issue must not be counted, labelled or commented on.
        broken = self.bin / "claude"
        broken.write_text("    #!/usr/bin/env bash\necho ran >> \"$(dirname \"$0\")/invocations\"\n")
        broken.chmod(0o755)
        result = self.run_driver("--max-issues", "1")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.invocations(), [])
        writes_file = self.bin / "gh_writes"
        writes = writes_file.read_text().splitlines() if writes_file.exists() else []
        # Creating the label at startup is not an issue write.
        self.assertEqual([w for w in writes if not w.startswith("label create")], [])
        logs = list(self.log_dir.glob("issue-716-*.json"))
        self.assertEqual(len(logs), 1, logs)
        text = logs[0].read_text()
        self.assertIn("issue_loop: cannot execute", text)
        self.assertNotIn("test reached past the claude stub", text)
        stops = [n for n in self.notifications() if "loop stopped" in n]
        self.assertTrue(any("cannot start claude" in n for n in stops), self.notifications())

    def test_an_agent_that_exits_126_is_an_attempt(self):
        # It ran: its result is read (a SECURITY-FIX line is reported) and the
        # loop goes on as after any failed run, not as after a launch failure.
        result = self.run_driver(
            "--max-issues", "1",
            STUB_CLAUDE_EXIT="126", STUB_CLAUDE_RESULT="half done.\\nSECURITY-FIX: #716 P4-291",
        )
        self.assertEqual(len(self.invocations()), 1)
        self.assertIn("issue #716: SECURITY-FIX: #716 P4-291", result.stdout)
        self.assertFalse(
            any("cannot start claude" in n for n in self.notifications()), self.notifications()
        )

    def test_a_prompt_too_large_to_launch_is_not_an_attempt(self):
        # The agent's argument list is too long to exec (E2BIG). The launcher
        # gets it through a pipe on its stdin, so the launcher starts and
        # reports the failure.
        prompt = self.root / "huge-prompt.md"
        prompt.write_text("x" * (3 * 1024 * 1024))
        result = self.run_driver("--max-issues", "1", "--prompt-file", str(prompt))
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.invocations(), [])
        writes_file = self.bin / "gh_writes"
        writes = writes_file.read_text().splitlines() if writes_file.exists() else []
        self.assertEqual([w for w in writes if not w.startswith("label create")], [])
        stops = [n for n in self.notifications() if "loop stopped" in n]
        self.assertTrue(any("cannot start claude" in n for n in stops), self.notifications())

    def test_a_log_dir_under_a_directory_others_can_write_is_refused(self):
        shared = self.root / "shared"
        shared.mkdir()
        shared.chmod(0o777)  # not sticky: another user could rename what is inside
        try:
            result = self.run_driver("--once", "--log-dir", str(shared / "logs"), mode="closed")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(self.invocations(), [])
            self.assertTrue(
                any("which other users can write" in n for n in self.notifications()),
                self.notifications(),
            )
            # Sticky, like /tmp: only an entry's owner can rename it.
            shared.chmod(0o1777)
            result = self.run_driver("--once", "--log-dir", str(shared / "logs"), mode="closed")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        finally:
            shared.chmod(0o700)

    @unittest.skipUnless(sys.platform == "darwin", "macOS ACL entries")
    def test_an_ancestor_acl_is_refused_only_when_it_allows_something(self):
        parent = self.root / "parent"
        parent.mkdir()
        log_dir = parent / "logs"
        try:
            # What macOS gives every home folder: deny-only entries.
            deny = ["/bin/chmod", "+a", "everyone deny delete", str(parent)]
            if subprocess.run(deny, capture_output=True).returncode != 0:
                self.skipTest("this file system does not take ACLs")
            result = self.run_driver("--once", "--log-dir", str(log_dir), mode="closed")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            subprocess.run(
                ["/bin/chmod", "+a", "everyone allow add_subdirectory,delete_child", str(parent)],
                check=True,
            )
            result = self.run_driver("--once", "--log-dir", str(log_dir), mode="closed")
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(
                any("whose ACL can grant" in n for n in self.notifications()), self.notifications()
            )
        finally:
            subprocess.run(["/bin/chmod", "-N", str(parent)], check=False)

    def test_an_existing_findings_dir_others_can_write_is_refused_not_repaired(self):
        security = self.log_dir / "security"
        security.mkdir(parents=True)
        self.log_dir.chmod(0o700)
        security.chmod(0o770)
        result = self.run_driver("--once", mode="closed")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(stat.S_IMODE(security.stat().st_mode), 0o770)
        self.assertTrue(
            any("writable by other users" in n for n in self.notifications()), self.notifications()
        )

    def test_a_log_dir_with_an_acl_is_refused(self):
        self.log_dir.mkdir(parents=True)
        self.log_dir.chmod(0o700)
        if sys.platform == "darwin":
            grant = ["/bin/chmod", "+a", "everyone allow add_file,delete_child", str(self.log_dir)]
        elif shutil.which("setfacl"):
            # r-x keeps the ACL mask, which `ls` shows as the group bits, from
            # making the mode itself group-writable: the ACL check must fire.
            grant = ["setfacl", "-m", "u:nobody:r-x", str(self.log_dir)]
        else:
            self.skipTest("no tool to set an ACL here")
        if subprocess.run(grant, capture_output=True).returncode != 0:
            self.skipTest("this file system does not take ACLs")
        if sys.platform == "darwin":
            # An extended attribute turns `ls -ld`'s `+` into `@`.
            subprocess.run(
                ["/usr/bin/xattr", "-w", "com.example.issue-loop-test", "1", str(self.log_dir)],
                check=True,
            )
        result = self.run_driver("--once", mode="closed")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.invocations(), [])
        self.assertTrue(any("has an ACL" in n for n in self.notifications()), self.notifications())

    def test_a_symlinked_log_dir_is_checked_where_it_points(self):
        shared = self.root / "shared"
        shared.mkdir()
        shared.chmod(0o775)
        self.log_dir.symlink_to(shared)
        result = self.run_driver("--once", mode="closed")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.invocations(), [])
        self.assertTrue(any("writable by other users" in n for n in self.notifications()), self.notifications())
        # The same link to a private directory is fine: what counts is the
        # directory the files go into.
        shared.chmod(0o700)
        result = self.run_driver("--once", mode="closed")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((shared / "security").is_dir())

    def test_a_first_start_under_a_group_writable_umask_works(self):
        result = self.run_driver("--once", mode="closed", umask=0o002)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(stat.S_IMODE(self.log_dir.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE((self.log_dir / "security").stat().st_mode), 0o700)

    def test_a_log_dir_others_can_write_is_refused(self):
        self.log_dir.mkdir(parents=True)
        self.log_dir.chmod(0o775)
        result = self.run_driver("--once", mode="closed")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.invocations(), [])
        self.assertTrue(any("writable by other users" in n for n in self.notifications()), self.notifications())

    def test_an_existing_run_log_is_never_reused(self):
        # The names the driver tries first: a world-readable old log, then a
        # FIFO, which a redirection would block on. It must skip both.
        self.log_dir.mkdir(parents=True)
        self.log_dir.chmod(0o700)
        stamp = "20261204-120000"
        planted = self.log_dir / f"issue-716-{stamp}.json"
        planted.write_text("old\n")
        planted.chmod(0o644)
        os.mkfifo(self.log_dir / f"issue-716-{stamp}-1.json")
        result = self.run_driver("--max-issues", "1", STUB_DATE_STAMP=stamp)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(planted.read_text(), "old\n")
        self.assertEqual(stat.S_IMODE(planted.stat().st_mode), 0o644)
        created = self.log_dir / f"issue-716-{stamp}-2.json"
        self.assertEqual(stat.S_IMODE(created.stat().st_mode), 0o600)
        self.assertIn('"is_error":false', created.read_text())

    def test_a_missing_queue_file_raises_a_notification_with_its_reason(self):
        self.queue.unlink()
        result = self.run_driver("--once")
        self.assertEqual(result.returncode, 1)
        stops = [n for n in self.notifications() if "loop stopped" in n]
        self.assertEqual(len(stops), 1, self.notifications())
        self.assertIn("queue file not found", stops[0])

    def test_a_symlinked_findings_dir_is_refused_and_its_target_left_alone(self):
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        elsewhere.chmod(0o755)
        self.log_dir.mkdir(parents=True)
        (self.log_dir / "security").symlink_to(elsewhere)
        result = self.run_driver("--once", mode="closed")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.invocations(), [])
        self.assertEqual(stat.S_IMODE(elsewhere.stat().st_mode), 0o755)
        self.assertTrue(any("symlink" in n for n in self.notifications()), self.notifications())

    def test_no_file_others_can_read_names_a_private_finding(self):
        finding = self.log_dir / "security" / "p4-999-heap-overflow-in-raw-data.md"
        # An agent that names its report anyway: the run log must not show it.
        self.run_driver(
            "--max-issues", "1", STUB_CLAUDE_FINDING=str(finding), STUB_CLAUDE_RESULT=f"see {finding.name}"
        )
        self.assertTrue(finding.exists())
        for path in self.log_dir.rglob("*"):
            if path.is_file() and stat.S_IMODE(path.stat().st_mode) & 0o044:
                self.assertNotIn(finding.name, path.read_text(errors="replace"), path)
        self.assertEqual(stat.S_IMODE(finding.parent.stat().st_mode), 0o700)

    def test_a_new_report_that_reuses_an_archived_name_is_announced(self):
        finding = self.log_dir / "security" / "raw-data.md"
        self.run_driver("--max-issues", "1", STUB_CLAUDE_FINDING=str(finding), STUB_CLAUDE_FINDING_TEXT="first")
        finding.unlink()  # the owner handled and archived it
        (self.bin / "notifications").unlink()
        result = self.run_driver(
            "--max-issues", "1", STUB_CLAUDE_FINDING=str(finding), STUB_CLAUDE_FINDING_TEXT="second"
        )
        self.assertIn(f"issue #716: private security finding recorded — {finding}", result.stdout)

    def test_an_unwritable_ledger_announces_rather_than_hides(self):
        self.run_driver("--max-issues", "1", STUB_CLAUDE_FINDING=str(self.log_dir / "security" / "f.md"))
        ledger = self.log_dir / "security" / ".announced"
        self.assertTrue(ledger.exists())
        # A directory cannot be appended to whatever the privileges (root can
        # write a 0400 file).
        ledger.unlink()
        ledger.mkdir()
        result = self.run_driver("--once", mode="closed")
        self.assertIn("an earlier run: private security finding recorded", result.stdout)
        self.assertIn("cannot write", result.stderr)

    def test_no_notification_shares_a_replaceable_group(self):
        # terminal-notifier keeps only the newest notification of a -group, so
        # a stop would hide the security alert raised just before it.
        finding = self.log_dir / "security" / "f.md"
        self.run_driver("--max-issues", "1", STUB_CLAUDE_FINDING=str(finding))
        self.assertGreaterEqual(len(self.notifications()), 2, self.notifications())
        self.assertFalse(any("-group" in n for n in self.notifications()), self.notifications())

    def test_a_missing_notifier_does_not_change_the_outcome(self):
        result = self.run_driver("--once", mode="closed", ISSUE_LOOP_NOTIFIER="no-such-notifier-xyz")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("queue empty — done", result.stdout)
        self.assertEqual(self.notifications(), [])

    def test_a_failed_lookup_exits_non_zero_and_launches_no_agent(self):
        result = self.run_driver("--once", mode="fail")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("could not pick an issue", result.stderr)
        self.assertNotIn("queue empty", result.stdout)
        self.assertEqual(self.invocations(), [])

    def test_an_exhausted_queue_is_a_clean_exit(self):
        # The control for the case above: every entry closed is not an error.
        result = self.run_driver("--once", mode="closed")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("queue empty — done", result.stdout)
        self.assertEqual(self.invocations(), [])

    def test_the_agent_gets_the_ranking_note_the_halt_command_and_the_repo_rules(self):
        result = self.run_driver("--max-issues", "1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(self.invocations()), 1)
        prompt = (self.bin / "prompt.txt").read_text()
        self.assertIn("Your task is GitHub issue #716", prompt)
        self.assertIn('Ranking note: "progressive output() panics on a corrupt frame"', prompt)
        self.assertIn("reproduce the problem on current main", prompt)
        # Run the halt command as the agent would, from another directory, and
        # check that it creates the sentinel the driver polls: the quoting is
        # whatever `printf %q` chose, so compare the effect, not the spelling.
        marker = "run exactly: "
        command = next(line for line in prompt.splitlines() if marker in line).split(marker, 1)[1]
        subprocess.run(["bash", "-c", command], cwd=self.root, check=True)
        self.assertTrue((self.log_dir / "STOP").exists())
        self.assertIn("Never change dependencies", prompt)  # from issue_loop_prompt.md

    def test_a_relative_log_dir_still_gives_an_absolute_halt_command(self):
        # The agent runs the command from its own worktree, so a relative
        # --log-dir must be resolved before it goes into the prompt.
        work = self.root / "caller"
        work.mkdir()
        env = dict(os.environ, PATH=f"{self.bin}:{self.failsafe}:{os.environ['PATH']}", STUB_GH_MODE="open")
        env.pop("CARGO_TARGET_DIR", None)
        result = subprocess.run(
            ["bash", str(DRIVER), "--queue-file", str(self.queue), "--log-dir", "rel logs",
             "--min-free-gb", "0", "--max-issues", "1"],
            capture_output=True, text=True, env=env, timeout=120, cwd=work,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        prompt = (self.bin / "prompt.txt").read_text()
        marker = "run exactly: "
        command = next(line for line in prompt.splitlines() if marker in line).split(marker, 1)[1]
        subprocess.run(["bash", "-c", command], cwd=self.root, check=True)
        self.assertTrue((work / "rel logs" / "STOP").exists())

    def test_a_full_repository_disk_launches_no_agent(self):
        repo_root = subprocess.run(
            ["git", "-C", str(DRIVER.parent), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        result = self.run_driver(
            "--once", "--max-issues", "1", "--min-free-gb", "1", STUB_DF_LOW=repo_root
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("(the repository)", result.stderr)
        self.assertEqual(self.invocations(), [])

    def test_an_unreadable_prompt_file_launches_no_agent(self):
        if os.geteuid() == 0:
            self.skipTest("root reads a mode-000 file")
        prompt_file = self.root / "prompt.md"
        prompt_file.write_text("rules\n")
        prompt_file.chmod(0)
        result = self.run_driver("--max-issues", "1", "--prompt-file", str(prompt_file))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.invocations(), [])

    def test_an_issue_placeholder_in_the_target_dir_may_name_a_new_directory(self):
        # "<root>/targets/{issue}/target": the per-issue parent does not exist
        # yet, but its fixed part does, so the override must still apply.
        (self.root / "targets").mkdir()
        template = str(self.root / "targets" / "{issue}" / "target")
        result = self.run_driver("--max-issues", "1", "--cargo-target-dir", template)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            self.invocations(), [f"CARGO_TARGET_DIR={self.root / 'targets' / '716' / 'target'}"]
        )

    def test_an_existing_literal_target_dir_is_exported_however_it_is_spelled(self):
        # A mounted volume named directly, with a trailing slash or a "/./".
        (self.root / "Volumes" / "Mounted").mkdir(parents=True)
        for target in (
            str(self.root / "Volumes" / "Mounted") + "/",
            str(self.root / "Volumes") + "/./Mounted",
        ):
            with self.subTest(target=target):
                (self.bin / "invocations").unlink(missing_ok=True)
                result = self.run_driver("--max-issues", "1", "--cargo-target-dir", target)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.invocations(), [f"CARGO_TARGET_DIR={target}"])

    def test_a_full_build_volume_launches_no_agent(self):
        # The build dir is inherited, not passed: the floor must still apply,
        # measured at the nearest existing directory of the effective target
        # (the full "volume"), not at a roomier ancestor or the missing path.
        volume = self.root / "volume"
        volume.mkdir()
        result = self.run_driver(
            # --max-issues bounds a regression to one stub run instead of retries.
            "--once", "--max-issues", "1", "--min-free-gb", "1",
            CARGO_TARGET_DIR=str(volume / "inherited" / "target"),
            STUB_DF_LOW=str(volume),
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("less than 1GB free", result.stderr)
        self.assertEqual(self.invocations(), [])

    def test_a_failed_free_space_probe_launches_no_agent(self):
        (self.root / "targets").mkdir()
        result = self.run_driver(
            "--once", "--max-issues", "1", "--cargo-target-dir", str(self.root / "targets" / "loop-{issue}"),
            STUB_DF_FAIL=str(self.root / "targets"),
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("cannot measure free space", result.stderr)
        self.assertEqual(self.invocations(), [])

    def test_a_failure_writing_the_first_part_of_the_prompt_launches_no_agent(self):
        result = self.run_driver("--max-issues", "1", STUB_CAT_FAIL_STDIN="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.invocations(), [])

    def test_a_relative_target_dir_is_refused(self):
        # Cargo resolves it from the agent's worktree, which the driver cannot
        # see, so neither the volume guard nor the disk floor could apply.
        result = self.run_driver("--once", "--max-issues", "1", "--cargo-target-dir", "target-{issue}")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertEqual(self.invocations(), [])
        inherited = self.run_driver("--once", "--max-issues", "1", CARGO_TARGET_DIR="target")
        self.assertEqual(inherited.returncode, 2, inherited.stdout + inherited.stderr)
        self.assertEqual(self.invocations(), [])

    def test_a_missing_literal_target_dir_is_not_exported(self):
        # "/Volumes/T7/" with T7 unplugged, however spelled (and the Linux
        # per-user "/media/$USER/T7" layout): its parent exists whether or not
        # the volume does, so only the target's own existence can tell. The
        # override is dropped visibly, never created.
        (self.root / "Volumes").mkdir()
        (self.root / "media" / "user").mkdir(parents=True)
        for target in (
            str(self.root / "Volumes" / "Absent") + "/",
            str(self.root / "Volumes") + "/./Absent",
            str(self.root / "media" / "user" / "T7"),
        ):
            with self.subTest(target=target):
                (self.bin / "invocations").unlink(missing_ok=True)
                result = self.run_driver("--max-issues", "1", "--cargo-target-dir", target)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.invocations(), ["CARGO_TARGET_DIR=unset"])
                self.assertIn("not applied", result.stdout + result.stderr)
                self.assertFalse(Path(target).exists())

    def test_an_empty_target_dir_argument_is_refused(self):
        result = self.run_driver("--once", "--max-issues", "1", "--cargo-target-dir", "")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertEqual(self.invocations(), [])

    def test_show_queue_ignores_the_build_dir(self):
        # Inspecting the queue runs no cargo, so a relative CARGO_TARGET_DIR
        # inherited from the shell must not stop it.
        result = self.run_driver("--show-queue", CARGO_TARGET_DIR="target")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("#716", result.stdout)

    def test_a_target_dir_on_an_absent_volume_is_not_exported(self):
        # An unmounted volume must not get a phantom directory on the system disk.
        template = str(self.root / "not-mounted" / "targets" / "loop-{issue}")
        result = self.run_driver("--max-issues", "1", "--cargo-target-dir", template)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.invocations(), ["CARGO_TARGET_DIR=unset"])


if __name__ == "__main__":
    unittest.main()
