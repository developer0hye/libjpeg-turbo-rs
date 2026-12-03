#!/usr/bin/env python3
"""Ranked work queue for `scripts/issue_loop.sh --queue-file`.

Without a queue the loop takes the oldest eligible issue, which says nothing about
what matters most. A queue file lists issue numbers in the order to work them,
one per line with an optional reason; the loop re-reads it before every pick,
so it can be re-ranked while the loop runs without restarting it.

    #716 progressive output() panics on a corrupt 4-component stream
    615: jpeg_read_raw_data writes past DCT-sized caller rows
    # Tier 2 -- "#" then a space, or any other text, is a comment

The pick is the first entry, in file order, that is an open issue (not a pull
request) and eligible: not labelled blocked or skip, and carrying the required
label if one is set. Each entry is looked up on its own (`gh issue view`), in
order, stopping at the pick, so the answer does not depend on how many issues
the repository has. A failed lookup is an error (exit 3), never an exhausted
queue, and a line that starts like an entry but does not parse is reported on
stderr, never dropped quietly.

    scripts/issue_loop_queue.py next QUEUE [--blocked-label L] [--skip-label L] [--require-label L]
    scripts/issue_loop_queue.py show QUEUE [same options]

Exit status: 0 (with "<number>\\t<reason>" on stdout, or nothing when the
queue is exhausted), 2 when the queue file cannot be read, 3 when a lookup
fails. Unit tests: scripts/tests/test_issue_loop_queue.py.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable, NamedTuple, Optional

# "#615 reason", "615 reason" or "#615: reason". The digits, or a colon right
# after them, must end at whitespace or the end of the line, so "# Tier 1"
# (hash, then a space) is a heading and "2026-12-03 ..." is not issue 2026.
ENTRY_PATTERN = re.compile(r"^\s*#?(\d+):?(?:\s+(.*?))?\s*$")
# Anything that starts like an entry. A line matching this but not
# ENTRY_PATTERN is a likely typo and is reported.
ENTRY_LIKE_PATTERN = re.compile(r"^\s*#?\d")


class QueueEntry(NamedTuple):
    number: int
    reason: str


class IssueState(NamedTuple):
    state: str  # "OPEN" or "CLOSED", or "MERGED" for a merged pull request, as gh reports it
    labels: frozenset
    # `gh issue view` also answers for pull request numbers.
    is_pull_request: bool = False


class EligibilityPolicy(NamedTuple):
    blocked_label: str = ""
    skip_label: str = ""
    required_label: str = ""


class LookupFailed(Exception):
    """GitHub could not be asked; distinct from an issue that does not exist."""


# Returns None for a number that is neither an issue nor a pull request in this
# repository.
IssueLookup = Callable[[int], Optional[IssueState]]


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


def near_miss_lines(text: str) -> list[tuple[int, str]]:
    """(1-based line number, line) for lines that look like entries but are not."""
    return [
        (index, line.strip())
        for index, line in enumerate(text.splitlines(), start=1)
        if ENTRY_LIKE_PATTERN.match(line) and not ENTRY_PATTERN.match(line)
    ]


def ineligibility(issue: Optional[IssueState], policy: EligibilityPolicy) -> str:
    """Why an issue cannot be worked, or "" when it can."""
    if issue is None:
        return "not found"
    if issue.is_pull_request:
        return "is a pull request"
    if issue.state != "OPEN":
        return "closed"
    # GitHub search, which the oldest-first path filters with, ignores label
    # case; matching exactly here could dispatch an issue that path skips.
    labels = {label.casefold() for label in issue.labels}
    if policy.blocked_label and policy.blocked_label.casefold() in labels:
        return f"labelled {policy.blocked_label}"
    if policy.skip_label and policy.skip_label.casefold() in labels:
        return f"labelled {policy.skip_label}"
    if policy.required_label and policy.required_label.casefold() not in labels:
        return f"missing label {policy.required_label}"
    return ""


def pick_next(
    entries: list[QueueEntry], lookup: IssueLookup, policy: EligibilityPolicy
) -> Optional[QueueEntry]:
    """First eligible entry in file order; looks up no entry after it."""
    for entry in entries:
        if not ineligibility(lookup(entry.number), policy):
            return entry
    return None


def describe(entries: list[QueueEntry], lookup: IssueLookup, policy: EligibilityPolicy) -> list[str]:
    """One status line per entry, for `--show-queue`."""
    lines: list[str] = []
    chosen = False
    for rank, entry in enumerate(entries, start=1):
        reason_out = ineligibility(lookup(entry.number), policy)
        if reason_out:
            status = reason_out
        elif not chosen:
            status, chosen = "NEXT", True
        else:
            status = "queued"
        lines.append(f"{rank:>3}. #{entry.number:<5} {status:<26} {entry.reason}".rstrip())
    return lines


def gh_lookup(number: int) -> Optional[IssueState]:
    """Ask GitHub about one issue of the repository in the working directory."""
    result = subprocess.run(
        ["gh", "issue", "view", str(number), "--json", "state,labels,url"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        if "Could not resolve to an issue" in result.stderr:
            return None
        raise LookupFailed(f"gh issue view {number}: {result.stderr.strip() or 'exit ' + str(result.returncode)}")
    data = json.loads(result.stdout)
    return IssueState(
        state=data["state"],
        labels=frozenset(label["name"] for label in data["labels"]),
        is_pull_request="/pull/" in data.get("url", ""),
    )


def main(argv: list[str], lookup: IssueLookup = gh_lookup) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["next", "show"])
    parser.add_argument("queue_file")
    parser.add_argument("--blocked-label", default="")
    parser.add_argument("--skip-label", default="")
    parser.add_argument("--require-label", default="")
    args = parser.parse_args(argv)
    policy = EligibilityPolicy(args.blocked_label, args.skip_label, args.require_label)

    try:
        text = Path(args.queue_file).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        print(f"issue_loop_queue: cannot read {args.queue_file}: {error}", file=sys.stderr)
        return 2

    for line_number, line in near_miss_lines(text):
        print(
            f"issue_loop_queue: {args.queue_file} line {line_number} looks like an entry but is not one: {line!r}",
            file=sys.stderr,
        )

    entries = parse_queue(text)
    try:
        if args.command == "next":
            chosen = pick_next(entries, lookup, policy)
            if chosen is not None:
                print(f"{chosen.number}\t{chosen.reason}")
        else:
            for line in describe(entries, lookup, policy):
                print(line)
    except LookupFailed as error:
        print(f"issue_loop_queue: {error}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
