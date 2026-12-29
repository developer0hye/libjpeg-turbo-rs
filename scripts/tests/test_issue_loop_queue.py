"""Tests for the issue loop's ranked queue.

The queue file is edited by hand while the loop runs, so the parser has to
tell an entry from a comment the way a person writing it expects: `#615 why`
is issue 615, `# Tier 1` is a heading. A rule that read a heading as an entry,
or dropped an entry because of its punctuation, would send the loop to the
wrong issue without any error, so near-misses are reported, never dropped
quietly. The selection cases pin the property the loop relies on: the first
*eligible* entry in file order wins, never the oldest issue, and a GitHub
failure is an error, never an empty queue.
"""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from issue_loop_queue import (
    EligibilityPolicy,
    IssueState,
    LookupFailed,
    QueueEntry,
    describe,
    main,
    near_miss_lines,
    parse_queue,
    pick_next,
)

QUEUE = """\
# Ranked 2026-12-03. "#<digits> reason" lines are entries; this one is a comment.
# Tier 1 - crashes and memory safety

#716 progressive output() panics on a corrupt 4-component stream
615   jpeg_read_raw_data writes past DCT-sized caller rows
#612

; Tier 2
#650: colon form is an entry too
#615 a duplicate keeps the first reason
"""

POLICY = EligibilityPolicy(blocked_label="autofix-blocked", skip_label="autofix-skip")


def open_issue(*labels: str) -> IssueState:
    return IssueState(state="OPEN", labels=frozenset(labels))


CLOSED = IssueState(state="CLOSED", labels=frozenset())


class RecordingLookup:
    """A fake `gh issue view` that records which issues were asked about."""

    def __init__(self, states: dict):
        self.states = states
        self.asked: list[int] = []

    def __call__(self, number: int):
        self.asked.append(number)
        state = self.states.get(number)
        if isinstance(state, Exception):
            raise state
        return state


class ParseQueueTest(unittest.TestCase):
    def test_entries_keep_file_order_and_their_reasons(self):
        self.assertEqual(
            parse_queue(QUEUE),
            [
                QueueEntry(716, "progressive output() panics on a corrupt 4-component stream"),
                QueueEntry(615, "jpeg_read_raw_data writes past DCT-sized caller rows"),
                QueueEntry(612, ""),
                QueueEntry(650, "colon form is an entry too"),
            ],
        )

    def test_headings_and_blank_lines_are_not_entries(self):
        self.assertEqual(parse_queue("# only a heading\n\n; another\n"), [])
        self.assertEqual(parse_queue(""), [])

    def test_a_line_that_starts_like_an_entry_but_is_not_one_is_reported(self):
        text = "#716 fine\n2026-12-03 ranked today\n#12abc typo\n# Tier 1\n"
        self.assertEqual([entry.number for entry in parse_queue(text)], [716])
        self.assertEqual(
            near_miss_lines(text),
            [(2, "2026-12-03 ranked today"), (3, "#12abc typo")],
        )


class PickNextTest(unittest.TestCase):
    def setUp(self):
        self.entries = parse_queue(QUEUE)

    def test_the_first_eligible_entry_wins_over_a_lower_issue_number(self):
        # 612 and 650 are older issues than 716; rank, not age, decides.
        lookup = RecordingLookup({716: open_issue(), 615: open_issue(), 612: open_issue()})
        self.assertEqual(pick_next(self.entries, lookup, POLICY).number, 716)

    def test_closed_blocked_and_skipped_entries_are_passed_over(self):
        lookup = RecordingLookup(
            {
                716: CLOSED,
                615: open_issue("autofix-blocked"),
                612: open_issue("autofix-skip", "bug"),
                650: open_issue("bug"),
            }
        )
        self.assertEqual(pick_next(self.entries, lookup, POLICY).number, 650)

    def test_lookups_stop_at_the_pick(self):
        # One API call per entry, and none past the first eligible one.
        lookup = RecordingLookup({716: CLOSED, 615: open_issue(), 612: open_issue()})
        pick_next(self.entries, lookup, POLICY)
        self.assertEqual(lookup.asked, [716, 615])

    def test_labels_match_case_insensitively_like_github_search(self):
        # The oldest-first path filters with GitHub search, which ignores case;
        # the ranked path must not dispatch an issue that path would skip.
        lookup = RecordingLookup({716: open_issue("Autofix-Skip"), 615: open_issue("Loop-OK")})
        self.assertEqual(pick_next(self.entries, lookup, POLICY).number, 615)
        policy = POLICY._replace(required_label="loop-ok")
        lookup = RecordingLookup({716: open_issue(), 615: open_issue("LOOP-ok")})
        self.assertEqual(pick_next(self.entries, lookup, policy).number, 615)

    def test_a_required_label_narrows_the_queue(self):
        policy = POLICY._replace(required_label="loop-ok")
        lookup = RecordingLookup({716: open_issue(), 615: open_issue("loop-ok")})
        self.assertEqual(pick_next(self.entries, lookup, policy).number, 615)

    def test_an_unknown_number_is_skipped_not_fatal(self):
        lookup = RecordingLookup({716: None, 615: open_issue()})
        self.assertEqual(pick_next(self.entries, lookup, POLICY).number, 615)

    def test_a_pull_request_number_is_never_picked(self):
        # `gh issue view` answers for pull requests too; an agent told to fix
        # "issue #715" when 715 is a PR would work the wrong thing.
        lookup = RecordingLookup(
            {716: IssueState(state="OPEN", labels=frozenset(), is_pull_request=True), 615: open_issue()}
        )
        self.assertEqual(pick_next(self.entries, lookup, POLICY).number, 615)
        lines = describe(parse_queue("#716 x\n"), lookup, POLICY)
        self.assertIn("is a pull request", lines[0])

    def test_nothing_eligible_means_the_queue_is_exhausted(self):
        lookup = RecordingLookup({716: CLOSED, 615: CLOSED, 612: CLOSED, 650: CLOSED})
        self.assertIsNone(pick_next(self.entries, lookup, POLICY))
        self.assertIsNone(pick_next([], lookup, POLICY))

    def test_a_failed_lookup_is_an_error_not_an_exhausted_queue(self):
        lookup = RecordingLookup({716: LookupFailed("gh: network down")})
        with self.assertRaises(LookupFailed):
            pick_next(self.entries, lookup, POLICY)


class DescribeTest(unittest.TestCase):
    def test_every_entry_says_why_it_is_or_is_not_next(self):
        lookup = RecordingLookup(
            {
                716: open_issue("autofix-blocked"),
                615: CLOSED,
                612: open_issue(),
                650: None,
            }
        )
        lines = describe(parse_queue(QUEUE), lookup, POLICY._replace(required_label=""))
        self.assertEqual(len(lines), 4)
        self.assertIn("labelled autofix-blocked", lines[0])
        self.assertIn("closed", lines[1])
        self.assertIn("NEXT", lines[2])
        self.assertIn("not found", lines[3])

    def test_a_missing_required_label_is_not_reported_as_blocked(self):
        lookup = RecordingLookup({716: open_issue()})
        lines = describe(parse_queue("#716 x\n"), lookup, POLICY._replace(required_label="loop-ok"))
        self.assertIn("missing label loop-ok", lines[0])
        self.assertNotIn("blocked", lines[0])


class MainTest(unittest.TestCase):
    def run_main(self, argv: list, lookup) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv, lookup=lookup)
        return code, out.getvalue(), err.getvalue()

    def write_queue(self, tmp: str, text: str = QUEUE) -> str:
        path = Path(tmp) / "queue.txt"
        path.write_text(text)
        return str(path)

    def test_next_prints_number_and_reason_tab_separated(self):
        lookup = RecordingLookup({716: CLOSED, 615: open_issue()})
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = self.run_main(["next", self.write_queue(tmp)], lookup)
        self.assertEqual(code, 0)
        self.assertEqual(out, "615\tjpeg_read_raw_data writes past DCT-sized caller rows\n")

    def test_next_prints_nothing_when_exhausted(self):
        lookup = RecordingLookup({})
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = self.run_main(["next", self.write_queue(tmp)], lookup)
        self.assertEqual((code, out), (0, ""))

    def test_a_lookup_failure_exits_3_with_no_pick(self):
        lookup = RecordingLookup({716: LookupFailed("gh: HTTP 502")})
        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = self.run_main(["next", self.write_queue(tmp)], lookup)
        self.assertEqual((code, out), (3, ""))
        self.assertIn("HTTP 502", err)

    def test_a_missing_queue_file_exits_2(self):
        # Treating a typo'd path as "nothing to do" would idle the loop silently.
        with tempfile.TemporaryDirectory() as tmp:
            code, _, _ = self.run_main(["next", str(Path(tmp) / "absent.txt")], RecordingLookup({}))
        self.assertEqual(code, 2)

    def test_an_undecodable_queue_file_exits_2_like_an_unreadable_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "queue.txt"
            path.write_bytes(b"#716 \xff\xfe not utf-8\n")
            code, out, err = self.run_main(["next", str(path)], RecordingLookup({}))
        self.assertEqual((code, out), (2, ""))
        self.assertIn("cannot read", err)

    def test_near_misses_are_warned_on_stderr(self):
        lookup = RecordingLookup({716: open_issue()})
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_queue(tmp, "#716 ok\n#71six typo\n")
            code, out, err = self.run_main(["next", path], lookup)
        self.assertEqual((code, out), (0, "716\tok\n"))
        self.assertIn("line 2", err)


if __name__ == "__main__":
    unittest.main()
