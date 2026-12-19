"""Installed coordinators stop admitting when their published runtime changes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.runtime_layout import RuntimeLayout, RuntimeRef


class CoordinatorDraining(RuntimeError):
    """The runtime changed before this request was submitted."""

    root: Path
    published: Path

    def __init__(self, message: str, *, root: Path, published: Path) -> None:
        super().__init__(message)
        self.root = root
        self.published = published

    def published_runtime(self) -> RuntimeRef:
        return RuntimeRef(self.published.resolve(strict=True))


class CoordinatorLifetime:
    """An unmanaged development interpreter has no published generation to follow."""

    @classmethod
    def running(cls) -> CoordinatorLifetime:
        runtime = RuntimeRef.running()
        layout = RuntimeLayout.default()
        if runtime.root.is_relative_to(layout.runtimes.resolve()):
            return PublishedCoordinator(runtime.root, layout.current)
        return cls()

    def refreshed(self) -> CoordinatorLifetime:
        return self

    def require_admission(self) -> None:
        return

    def keep_alive(self, *, active: bool, lingering: bool) -> bool:
        return active or lingering


@dataclass(frozen=True)
class PublishedCoordinator(CoordinatorLifetime):
    """One immutable runtime may admit only while it is the published current runtime."""

    root: Path
    current: Path

    def refreshed(self) -> CoordinatorLifetime:
        published = self.current.resolve(strict=True)
        if published != self.root:
            return DrainingCoordinator(self.root, published)
        return self


@dataclass(frozen=True)
class DrainingCoordinator(CoordinatorLifetime):
    """Finish every accepted execution, refuse new submissions, then exit without lingering."""

    root: Path
    published: Path

    def require_admission(self) -> None:
        raise CoordinatorDraining(
            f'NRA runtime changed from {self.root} to {self.published}; '
            'this coordinator is draining accepted work. This request was not submitted. '
            'Start a new command through the published nra launcher.',
            root=self.root,
            published=self.published,
        )

    def keep_alive(self, *, active: bool, lingering: bool) -> bool:
        return active
