"""Offline tests for `scripts/issue_loop.sh` itself, with stub `gh` and `claude`.

The queue helper's own tests cannot see what the driver does with its answer:
the first version of the ranked queue had a helper that failed correctly and a
driver that discarded the failure and reported "queue empty — done", exit 0.
These run the real driver with a `gh` that answers from a mode variable and a
`claude` that records its invocation instead of starting an agent, and pin
the contracts an unattended run depends on: an error is not an empty queue,
an agent is never launched with a partial prompt, and what the agent is told
(the ranking note, the absolute halt command, the repository rules) arrives.
"""

import os
import stat
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

DRIVER = Path(__file__).resolve().parents[1] / "issue_loop.sh"

GH_STUB = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    args="$*"
    case "$1 $2" in
      "api user") echo stub-user ;;
      "label create"|"issue edit"|"issue comment") exit 0 ;;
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
    echo '{"is_error":false,"result":"stub"}'
    """
)


class DriverTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        for name, body in (("gh", GH_STUB), ("claude", CLAUDE_STUB)):
            path = self.bin / name
            path.write_text(body)
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
        # A space in the log dir checks that the halt command is quoted.
        self.log_dir = self.root / "loop logs"
        self.queue = self.root / "QUEUE"
        self.queue.write_text("# ranked\n#716 progressive output() panics on a corrupt frame\n")

    def tearDown(self):
        self.tmp.cleanup()

    def run_driver(self, *args: str, mode: str = "open") -> subprocess.CompletedProcess:
        env = dict(os.environ, PATH=f"{self.bin}:{os.environ['PATH']}", STUB_GH_MODE=mode)
        env.pop("CARGO_TARGET_DIR", None)
        return subprocess.run(
            ["bash", str(DRIVER), "--queue-file", str(self.queue), "--log-dir", str(self.log_dir),
             "--min-free-gb", "0", *args],
            capture_output=True, text=True, env=env, timeout=120,
        )

    def invocations(self) -> list:
        path = self.bin / "invocations"
        return path.read_text().splitlines() if path.exists() else []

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
        # The driver resolves the log dir with `pwd` (logical path), not realpath.
        stop = str(self.log_dir / "STOP").replace(" ", "\\ ")
        self.assertIn(f"touch {stop}", prompt)
        self.assertIn("Never change dependencies", prompt)  # from issue_loop_prompt.md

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

    def test_a_target_dir_on_an_absent_volume_is_not_exported(self):
        # An unmounted volume must not get a phantom directory on the system disk.
        template = str(self.root / "not-mounted" / "targets" / "loop-{issue}")
        result = self.run_driver("--max-issues", "1", "--cargo-target-dir", template)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.invocations(), ["CARGO_TARGET_DIR=unset"])


if __name__ == "__main__":
    unittest.main()
