"""Read an installed NRA build through its own runtime manifest."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Protocol

from nominal_refactor_advisor.runtime_layout import RuntimeRef


class ProjectObservationConstructor[T](Protocol):
    """The observing process supplies its record without becoming an NRA dependency."""

    def __call__(self, *, repository: str, revision: str, prefix: Path) -> T: ...


def observe[T](record_type: ProjectObservationConstructor[T]) -> T:
    """Read this installed NRA's identity into the observer's own record."""
    runtime = RuntimeRef.running()
    if not Path(inspect.getfile(RuntimeRef)).resolve(strict=True).is_relative_to(runtime.root):
        raise ValueError(f"NRA's runtime provider was imported outside {runtime.root}")
    manifest = runtime.manifest
    return record_type(
        repository=manifest.repository, revision=manifest.revision, prefix=runtime.root,
    )
