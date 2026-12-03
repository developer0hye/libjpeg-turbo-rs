#!/usr/bin/env python3
"""Ranked work queue for `scripts/issue_loop.sh --queue-file`.

Without a queue the loop takes the oldest open issue, which says nothing about
what matters most. A queue file lists issue numbers in the order to work them,
one per line with an optional reason; the loop re-reads it before every pick,
so it can be re-ranked while the loop runs without restarting it.

    #715 progressive output() panics on a corrupt 4-component stream
    615  jpeg_read_raw_data writes past DCT-sized caller rows
    # Tier 2 -- a line that is not "#<digits>" or "<digits>" is a comment

The pick is the first entry, in file order, that is still eligible: open and
carrying neither the blocked nor the skip label. The loop asks GitHub for that
set and passes it in, so this file holds no GitHub logic and is unit-tested
offline (`scripts/tests/test_issue_loop_queue.py`).

    scripts/issue_loop_queue.py next QUEUE --eligible 612 615 650
    scripts/issue_loop_queue.py show QUEUE --eligible 612 --open 612 615
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import NamedTuple

# "#615 reason" or "615 reason": digits must end at whitespace or end of line,
# so "# Tier 1" (hash, then a space) and "2026-12-03 ..." stay comments.
ENTRY_PATTERN = re.compile(r"^\s*#?(\d+)(?:\s+(.*?))?\s*$")


class QueueEntry(NamedTuple):
    number: int
    reason: str


def parse_queue(text: str) -> list[QueueEntry]:
    """Entries in file order; a repeated number keeps its first position."""
    entries: list[QueueEntry] = []
    seen: set[int] = set()
    for line in text.splitlines():
        match = ENTRY_PATTERN.match(line)
        if match is None:
            continue
        number = int(match.group(1))
        if number in seen:
            continue
        seen.add(number)
        entries.append(QueueEntry(number, match.group(2) or ""))
    return entries


def pick_next(entries: list[QueueEntry], eligible: set[int]) -> QueueEntry | None:
    for entry in entries:
        if entry.number in eligible:
            return entry
    return None


def describe(entries: list[QueueEntry], open_issues: set[int], eligible: set[int]) -> list[str]:
    """One status line per entry, for `--show-queue`."""
    chosen = pick_next(entries, eligible)
    lines: list[str] = []
    for rank, entry in enumerate(entries, start=1):
        if chosen is not None and entry.number == chosen.number:
            status = "NEXT"
        elif entry.number in eligible:
            status = "queued"
        elif entry.number in open_issues:
            status = "blocked/skip"
        else:
            status = "closed"
        lines.append(f"{rank:>3}. #{entry.number:<5} {status:<12} {entry.reason}".rstrip())
    return lines


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["next", "show"])
    parser.add_argument("queue_file")
    parser.add_argument("--eligible", nargs="*", type=int, default=[])
    parser.add_argument("--open", nargs="*", type=int, default=[], dest="open_issues")
    args = parser.parse_args(argv)

    try:
        text = Path(args.queue_file).read_text(encoding="utf-8")
    except OSError as error:
        print(f"issue_loop_queue: cannot read {args.queue_file}: {error}", file=sys.stderr)
        return 2

    entries = parse_queue(text)
    eligible = set(args.eligible)
    if args.command == "next":
        chosen = pick_next(entries, eligible)
        if chosen is not None:
            print(f"{chosen.number}\t{chosen.reason}")
        return 0

    for line in describe(entries, set(args.open_issues) | eligible, eligible):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
