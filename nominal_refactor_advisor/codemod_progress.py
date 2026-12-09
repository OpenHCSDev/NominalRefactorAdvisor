"""What an `nra codemod` run is doing, as it does it.

A codemod over a large repository spends tens of seconds parsing, typing receivers and
proving its edits. Each phase prints one line to stderr when it starts, with the time
since the run began, so a run cut off by a timeout shows which phase it was in. Only
`nra codemod` turns this on; scans and queries that share these phases stay quiet.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic
from typing import ClassVar


@dataclass(frozen=True)
class CodemodProgress:
    """The clock of one codemod run."""

    started: float

    _active: ClassVar[list[CodemodProgress]] = []
    """The run in progress, process-wide: the type check reports from its own thread."""

    @classmethod
    @contextmanager
    def run(cls) -> Iterator[CodemodProgress]:
        """Report phases for the duration of one codemod run."""

        progress = cls(monotonic())
        cls._active.append(progress)
        try:
            yield progress
        finally:
            cls._active.remove(progress)
            progress._line("finished")

    @classmethod
    def phase(cls, description: str) -> None:
        """Announce the phase the active run is starting; nothing outside a run."""

        for active in cls._active[-1:]:
            active._line(description)

    def _line(self, description: str) -> None:
        print(f"nra codemod [{monotonic() - self.started:6.1f}s] {description}", file=sys.stderr, flush=True)
