"""Tests for high-forwarder-ratio hosts, multi-hop pass-through chains, and horizontal classitis."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.detectors._anti_cheat_seals import (
    SingleOwnerPassthroughFacadeDetector,
)
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._slop_factories import (
    HorizontalSubclassExplosionDetector,
)


def _scan(tmp_path: Path, files: dict[str, str], detector: object) -> list[object]:
    root = tmp_path / "pkg"
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text("", encoding="utf-8")
    mods: list[ParsedModule] = []
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        tree = ast.parse(content, filename=str(path))
        mod_name = ".".join(path.relative_to(tmp_path).with_suffix("").parts)
        mods.append(ParsedModule(path=path, module_name=mod_name, source=content, module=tree))
    module_set = ParsedModuleSet.of(mods)
    return detector.detect_focused_report_scope(module_set, DetectorConfig(), lambda _p: True)  # type: ignore[attr-defined,no-any-return]


def test_high_forwarder_ratio_host_flagged_with_many_callers(tmp_path: Path) -> None:
    findings = _scan(
        tmp_path,
        {
            "host.py": """
class Connection:
    def open(self) -> int:
        return 1
    def close(self) -> int:
        return 2
    def send(self, payload: str) -> str:
        return payload
    def recv(self) -> str:
        return "ok"

class ThinHost:
    def __init__(self, conn: Connection) -> None:
        self._conn = conn
    def open(self) -> int:
        return self._conn.open()
    def close(self) -> int:
        return self._conn.close()
    def send(self, payload: str) -> str:
        return self._conn.send(payload)
    def recv(self) -> str:
        return self._conn.recv()

def c1() -> ThinHost:
    return ThinHost(Connection())
def c2() -> ThinHost:
    return ThinHost(Connection())
def c3() -> ThinHost:
    return ThinHost(Connection())
def c4() -> ThinHost:
    return ThinHost(Connection())
""",
        },
        SingleOwnerPassthroughFacadeDetector(),
    )
    assert any("ThinHost" in f"{getattr(f, 'summary', '')} {getattr(f, 'evidence', '')}" for f in findings)


def test_multi_hop_forwarder_chain_flagged(tmp_path: Path) -> None:
    findings = _scan(
        tmp_path,
        {
            "chain.py": """
class Connection:
    def fetch(self) -> int:
        return 1
    def push(self, x: int) -> int:
        return x

class Scope:
    def __init__(self, conn: Connection) -> None:
        self._conn = conn
    def fetch(self) -> int:
        return self._conn.fetch()
    def push(self, x: int) -> int:
        return self._conn.push(x)

class Host:
    def __init__(self, scope: Scope) -> None:
        self._scope = scope
    def fetch(self) -> int:
        return self._scope.fetch()
    def push(self, x: int) -> int:
        return self._scope.push(x)

class Window:
    def __init__(self, host: Host) -> None:
        self._host = host
    def fetch(self) -> int:
        return self._host.fetch()
    def push(self, x: int) -> int:
        return self._host.push(x)
""",
        },
        SingleOwnerPassthroughFacadeDetector(),
    )
    messages = [f"{getattr(f, 'summary', '')} {getattr(f, 'evidence', '')}" for f in findings]
    assert any("Window" in m or "Host" in m for m in messages)


def test_stateful_collaborator_not_flagged_as_passthrough(tmp_path: Path) -> None:
    findings = _scan(
        tmp_path,
        {
            "service.py": """
class Backend:
    def fetch(self, key: str) -> str:
        return key

class CachingService:
    def __init__(self, backend: Backend) -> None:
        self._backend = backend
        self._cache: dict[str, str] = {}
    def get(self, key: str) -> str:
        if key not in self._cache:
            self._cache[key] = self._backend.fetch(key)
        return self._cache[key]
    def invalidate(self, key: str) -> None:
        self._cache.pop(key, None)
    def size(self) -> int:
        return len(self._cache)
    def clear(self) -> None:
        self._cache.clear()
""",
        },
        SingleOwnerPassthroughFacadeDetector(),
    )
    assert not any("CachingService" in f"{getattr(f, 'summary', '')} {getattr(f, 'evidence', '')}" for f in findings)


def test_horizontal_subclass_explosion_flags_hollow_classitis(tmp_path: Path) -> None:
    findings = _scan(
        tmp_path,
        {
            "actions.py": """
class BaseAction:
    name: str = ""
    def run(self) -> str:
        return self.name

class OpenAction(BaseAction):
    name = "open"

class SaveAction(BaseAction):
    name = "save"

class CloseAction(BaseAction):
    name = "close"

class CopyAction(BaseAction):
    name = "copy"

class PasteAction(BaseAction):
    name = "paste"

class CutAction(BaseAction):
    name = "cut"
""",
        },
        HorizontalSubclassExplosionDetector(),
    )
    assert len(findings) == 1
    assert "BaseAction" in f"{getattr(findings[0], 'summary', '')} {getattr(findings[0], 'evidence', '')}"


def test_horizontal_subclass_explosion_ignores_rich_subclasses_and_dataclasses(
    tmp_path: Path,
) -> None:
    findings = _scan(
        tmp_path,
        {
            "models.py": """
from dataclasses import dataclass
from enum import Enum

class BaseHandler:
    def prepare(self) -> int:
        return 0
    def execute(self) -> int:
        return 1

class HandlerA(BaseHandler):
    def prepare(self) -> int:
        return 1
    def execute(self) -> int:
        return 2

class HandlerB(BaseHandler):
    def prepare(self) -> int:
        return 3
    def execute(self) -> int:
        return 4

class HandlerC(BaseHandler):
    def prepare(self) -> int:
        return 5
    def execute(self) -> int:
        return 6

class HandlerD(BaseHandler):
    def prepare(self) -> int:
        return 7
    def execute(self) -> int:
        return 8

class HandlerE(BaseHandler):
    def prepare(self) -> int:
        return 9
    def execute(self) -> int:
        return 10

class HandlerF(BaseHandler):
    def prepare(self) -> int:
        return 11
    def execute(self) -> int:
        return 12

class BaseEvent:
    pass

@dataclass(frozen=True)
class E1(BaseEvent):
    x: int

@dataclass(frozen=True)
class E2(BaseEvent):
    x: int

@dataclass(frozen=True)
class E3(BaseEvent):
    x: int

@dataclass(frozen=True)
class E4(BaseEvent):
    x: int

@dataclass(frozen=True)
class E5(BaseEvent):
    x: int

@dataclass(frozen=True)
class E6(BaseEvent):
    x: int
""",
        },
        HorizontalSubclassExplosionDetector(),
    )
    assert findings == []


def test_horizontal_subclass_explosion_ignores_one_method_domain_algorithms(
    tmp_path: Path,
) -> None:
    """Reproduces 82985 (gate814): 9 one-method domain algorithms are NOT tiny hollow wrappers."""
    algo_classes = []
    for idx in range(9):
        algo_classes.append(
            f"""
class DomainAlgo{idx}(BaseAlgorithm):
    def solve(self, values: list[int]) -> int:
        total = 0
        for item in values:
            if item > {idx}:
                total += item * {idx + 1}
        return total
"""
        )
    findings = _scan(
        tmp_path,
        {
            "algorithms.py": (
                "class BaseAlgorithm:\n"
                "    def solve(self, values: list[int]) -> int:\n"
                "        raise NotImplementedError\n"
                + "".join(algo_classes)
            ),
        },
        HorizontalSubclassExplosionDetector(),
    )
    assert findings == []
