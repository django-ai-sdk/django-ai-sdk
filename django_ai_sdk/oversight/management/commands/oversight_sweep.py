from __future__ import annotations

import re
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from django.core.management.base import BaseCommand, CommandError

from django_ai_sdk.oversight.sweep import SWEEP_LIMIT, sweep

if TYPE_CHECKING:
    from argparse import ArgumentParser

UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}
AGE = re.compile(r"^\s*(\d+)\s*([smhd]?)\s*$")


def parse_age(text: str) -> timedelta:
    match = AGE.match(str(text))
    if match is None:
        raise ValueError(f"Expected an age such as 90s, 30m, 2h or 1d, got {text!r}")
    amount, unit = match.groups()
    return timedelta(**{UNITS[unit or "m"]: int(amount)})


class Command(BaseCommand):
    help = (
        "Mark turns still open after --stale-after as interrupted, and queue reflection "
        "again for turns pending longer than --reflect-after or held by a lapsed lease."
    )

    def add_arguments(self, parser: ArgumentParser) -> None:
        parser.add_argument(
            "--stale-after",
            type=parse_age,
            default="30m",
            help="How long a turn may stay open: 90s, 30m, 2h, 1d (default 30m).",
        )
        parser.add_argument(
            "--reflect-after",
            type=parse_age,
            default="10m",
            help="How long reflection may stay pending before it is queued again (default 10m).",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=SWEEP_LIMIT,
            help="The most turns to take in one run (default 500).",
        )
        parser.add_argument(
            "--dry-run", action="store_true", help="Only count the turns; change nothing."
        )

    def handle(self, *args: Any, **options: Any) -> None:
        limit, dry_run = options["limit"], options["dry_run"]
        if limit < 1:
            raise CommandError("--limit must be at least 1")
        swept = sweep(
            stale_after=options["stale_after"],
            reflect_after=options["reflect_after"],
            limit=limit,
            dry_run=dry_run,
        )
        self._report(swept.interrupted, "swept", dry_run=dry_run)
        self._report(swept.requeued, "queued", dry_run=dry_run)

    def _report(self, count: int, done: str, *, dry_run: bool) -> None:
        self.stdout.write(
            f"{count} turn{'' if count == 1 else 's'} {'would be ' if dry_run else ''}{done}"
        )
