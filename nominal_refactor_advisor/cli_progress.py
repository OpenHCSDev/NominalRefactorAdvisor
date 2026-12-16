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

from nominal_refactor_advisor.heavy_run_progress import (
    HeavyRunProgress,
    StructuralProgress,
)


@dataclass(frozen=True)
class CliProgress:
    """Report actual phase transitions, without a timer or a second work state."""

    started: float
    command_prefix: ClassVar[tuple[str, ...]]
    heavy_progress_type: ClassVar[type[StructuralProgress]] = StructuralProgress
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
        elapsed = monotonic() - self.started
        if HeavyRunProgress.has_bound_publisher():
            self.heavy_progress_type(step=f"[{elapsed:6.1f}s] {description}").publish()
            return
        command = " ".join(self.command_prefix)
        sys.stderr.write(f"{command} [{elapsed:6.1f}s] {description}\n")
        sys.stderr.flush()
