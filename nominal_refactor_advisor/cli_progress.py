"""One CLI run clock, active scope and flushed stderr phases.

The scope is process-wide so work reported from a type-checking thread reaches
its CLI caller. Programmatic callers remain silent outside an explicit run.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic
from typing import ClassVar, Self


@dataclass(frozen=True)
class CliProgress:
    """Report actual phase transitions, without a timer or a second work state."""

    started: float
    command_prefix: ClassVar[tuple[str, ...]]
    _active: ClassVar[list[CliProgress]] = []

    @classmethod
    @contextmanager
    def run(cls) -> Iterator[Self]:
        progress = cls(monotonic())
        cls._active.append(progress)
        try:
            progress._line("starting")
            yield progress
        finally:
            cls._active.remove(progress)
        # An exception still unwinds the scope, but must not announce completion.
        progress._line("finished")

    @classmethod
    def phase(cls, description: str) -> None:
        for active in cls._active[-1:]:
            active._line(description)

    def _line(self, description: str) -> None:
        command = " ".join(self.command_prefix)
        print(
            f"{command} [{monotonic() - self.started:6.1f}s] {description}",
            file=sys.stderr,
            flush=True,
        )
