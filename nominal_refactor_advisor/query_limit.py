"""`--limit N` for a query listing: its first N rows, or every row when N is 0.

"0 means all" used to be written at each of about thirty listing sites
(`rows if limit <= 0 else rows[:limit]`, then `if limit > 0 and len(rows) > limit:` before a
"+N more" line). One of them drifted: `query symbol`'s references stopped at `shown >= limit`, so
`--limit 0` listed nothing (pm-trainer-b-chat, #nra 31011). The argument decodes into this family
once, and each listing asks it.
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass


class ResultLimit(ABC):
    """How many rows of one listing to show."""

    @staticmethod
    def parse(text: str) -> ResultLimit:
        """`--limit`'s value: N > 0 shows the first N rows, 0 or less shows every row."""
        rows = int(text)
        return FirstRows(rows) if rows > 0 else AllRows()

    @classmethod
    def add_argument(cls, parser: argparse.ArgumentParser, *, default: int, what: str) -> None:
        """Declare `--limit` on a verb: `what` names the rows it bounds."""
        parser.add_argument(
            "--limit",
            type=cls.parse,
            default=cls.parse(str(default)),
            metavar="N",
            help=f"{what} to print (default: {default}; 0 = all)",
        )

    @abstractmethod
    def take[Row](self, rows: Sequence[Row]) -> Sequence[Row]:
        """The rows this limit shows."""

    @abstractmethod
    def full(self, shown: int) -> bool:
        """Whether `shown` rows already fill this limit."""

    @abstractmethod
    def within(self, cap: int) -> ResultLimit:
        """This limit, but never more than `cap` rows unless every row was asked for."""

    @abstractmethod
    def or_first(self, rows: int) -> ResultLimit:
        """This limit, with "every row" read as the first `rows` rows."""

    def more(self, total: int, indent: str) -> list[str]:
        """The line saying how many of `total` rows `take` left out, if any."""
        return self.hidden_line(total, len(self.take(range(total))), indent)

    @staticmethod
    def hidden_line(total: int, shown: int, indent: str) -> list[str]:
        """The line saying `total - shown` rows were left out, if any were."""
        hidden = total - shown
        return [f"{indent}... +{hidden} more (pass --limit 0 to expand)"] if hidden > 0 else []


@dataclass(frozen=True)
class AllRows(ResultLimit):
    def take[Row](self, rows: Sequence[Row]) -> Sequence[Row]:
        return rows

    def full(self, shown: int) -> bool:
        return False

    def within(self, cap: int) -> ResultLimit:
        return self

    def or_first(self, rows: int) -> ResultLimit:
        return FirstRows(rows)


@dataclass(frozen=True)
class FirstRows(ResultLimit):
    rows: int

    def take[Row](self, rows: Sequence[Row]) -> Sequence[Row]:
        return rows[: self.rows]

    def full(self, shown: int) -> bool:
        return shown >= self.rows

    def within(self, cap: int) -> ResultLimit:
        return FirstRows(min(self.rows, cap))

    def or_first(self, rows: int) -> ResultLimit:
        return self
