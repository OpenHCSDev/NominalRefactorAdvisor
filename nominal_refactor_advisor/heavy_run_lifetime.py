from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from nominal_refactor_advisor.runtime_layout import RuntimeLayout, RuntimeRef

class CoordinatorDraining(RuntimeError):
    root: Path
    published: Path
    def __init__(self, message: str, *, root: Path, published: Path) -> None:
        super().__init__(message)
        self.root = root
        self.published = published
    def published_runtime(self) -> RuntimeRef: return RuntimeRef(self.published.resolve(strict=True))

@dataclass(frozen=True, kw_only=True)
class CoordinatorLifetime:
    @classmethod
    def running(cls) -> CoordinatorLifetime:
        runtime = RuntimeRef.running()
        layout = RuntimeLayout.default()
        return PublishedCoordinator(runtime.root, layout.current) if runtime.root.is_relative_to(layout.runtimes.resolve()) else cls()
    _state: tuple[object, ...] = ()
    _fn_refreshed: object = None
    def refreshed(self) -> CoordinatorLifetime: return self._fn_refreshed(self) if self._fn_refreshed is not None else self
    def require_admission(self) -> None: return
    def keep_alive(self, *, active: bool, lingering: bool) -> bool: return active or lingering

def _publishedcoordinator_refreshed(self): return DrainingCoordinator(self._state[0], published) if (published := self._state[1].resolve(strict=True)) != self._state[0] else self
def PublishedCoordinator(root: Path, current: Path) -> CoordinatorLifetime: return CoordinatorLifetime(_state=(root, current), _fn_refreshed=_publishedcoordinator_refreshed)
@dataclass(frozen=True)
class DrainingCoordinator(CoordinatorLifetime):
    root: Path
    published: Path
    def require_admission(self) -> None: raise CoordinatorDraining(f'NRA runtime changed from {self.root} to {self.published}; this coordinator is draining accepted work. This request was not submitted. Start a new command through the published nra launcher.', root=self.root, published=self.published)
    def keep_alive(self, *, active: bool, lingering: bool) -> bool: return active
