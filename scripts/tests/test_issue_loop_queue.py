"""Tests for the issue loop's ranked queue.

The queue file is edited by hand while the loop runs, so the parser has to
tell an entry from a comment the way a person writing it expects: `#615 why`
is issue 615, `# Tier 1` is a heading. A rule that read a heading as an entry,
or dropped an entry because of its prose, would send the loop to the wrong
issue without any error. The selection cases pin the property the loop relies
on: the first *eligible* entry in file order wins, never the oldest issue.
"""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from issue_loop_queue import QueueEntry, describe, main, parse_queue, pick_next

QUEUE = """\
# Ranked 2026-12-03. Lines that start with "#<digits>" or "<digits>" are entries.
# Tier 1 - crashes and memory safety

#715 progressive output() panics on a corrupt 4-component stream
615   jpeg_read_raw_data writes past DCT-sized caller rows
#612

; Tier 2
2026-12-03 is a date, not an entry
#650 12-bit multi-scan decodes return wrong pixels
#615 a duplicate keeps the first reason
"""


class ParseQueueTest(unittest.TestCase):
    def test_entries_keep_file_order_and_their_reasons(self):
        self.assertEqual(
            parse_queue(QUEUE),
            [
                QueueEntry(715, "progressive output() panics on a corrupt 4-component stream"),
                QueueEntry(615, "jpeg_read_raw_data writes past DCT-sized caller rows"),
                QueueEntry(612, ""),
                QueueEntry(650, "12-bit multi-scan decodes return wrong pixels"),
            ],
        )

    def test_headings_dates_and_blank_lines_are_not_entries(self):
        numbers = [entry.number for entry in parse_queue(QUEUE)]
        self.assertNotIn(2026, numbers)
        self.assertNotIn(1, numbers)

    def test_an_empty_file_is_an_empty_queue(self):
        self.assertEqual(parse_queue(""), [])
        self.assertEqual(parse_queue("# only a heading\n\n"), [])


class PickNextTest(unittest.TestCase):
    def setUp(self):
        self.entries = parse_queue(QUEUE)

    def test_the_first_eligible_entry_wins_over_a_lower_issue_number(self):
        # 612 and 650 are older issues than 715; rank, not age, decides.
        self.assertEqual(pick_next(self.entries, {612, 650, 715}).number, 715)

    def test_closed_or_blocked_entries_are_passed_over(self):
        # 715 is absent from the eligible set: closed, or labelled blocked/skip.
        self.assertEqual(pick_next(self.entries, {615, 650}).number, 615)

    def test_nothing_eligible_means_the_queue_is_exhausted(self):
        self.assertIsNone(pick_next(self.entries, {1, 2, 3}))
        self.assertIsNone(pick_next([], {715}))


class DescribeTest(unittest.TestCase):
    def test_every_entry_reports_why_it_is_or_is_not_next(self):
        lines = describe(parse_queue(QUEUE), open_issues={715, 612, 650}, eligible={612, 650})
        self.assertEqual(len(lines), 4)
        self.assertIn("blocked/skip", lines[0])  # open but not eligible
        self.assertIn("closed", lines[1])  # 615 is not open
        self.assertIn("NEXT", lines[2])  # 612 is the first eligible
        self.assertIn("queued", lines[3])


class MainTest(unittest.TestCase):
    def run_main(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(list(argv))
        return code, out.getvalue()

    def test_next_prints_number_and_reason_tab_separated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "queue.txt"
            path.write_text(QUEUE)
            code, out = self.run_main("next", str(path), "--eligible", "650", "615")
        self.assertEqual(code, 0)
        self.assertEqual(out, "615\tjpeg_read_raw_data writes past DCT-sized caller rows\n")

    def test_next_prints_nothing_when_exhausted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "queue.txt"
            path.write_text(QUEUE)
            code, out = self.run_main("next", str(path), "--eligible", "9")
        self.assertEqual(code, 0)
        self.assertEqual(out, "")

    def test_a_missing_queue_file_is_an_error_not_an_empty_queue(self):
        # Treating a typo'd path as "nothing to do" would idle the loop silently.
        with tempfile.TemporaryDirectory() as tmp:
            code, _ = self.run_main("next", str(Path(tmp) / "absent.txt"), "--eligible", "1")
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
