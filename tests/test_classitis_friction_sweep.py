"""Tests for the Classitis Nuking Friction Sweep:
1. Subset-only `collapse-stateful-leaves-to-enum` + trivial constant-return method lifting.
2. Stronger `dto_overlap` -> `merge-parallel-classes` promotion (absorbable optional fields).
3. `delete_dead_module` default non-prod & build-hook exclusions with explicit `subtrees` override.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

from nominal_refactor_advisor.codemod_cli import run_codemod
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.leverage import (
    _is_default_excluded_dead_module,
    _is_parallel_merge_subsumed,
)
from nominal_refactor_advisor.refactors.classitis_codemods import (
    CollapseStatefulLeavesToEnumOperation,
)


def _apply_op(root: Path, op: CollapseStatefulLeavesToEnumOperation) -> dict[str, str]:
    run_codemod((op,), paths=[root], apply=True)
    return {
        str(p.relative_to(root)): p.read_text(encoding="utf-8")
        for p in sorted(root.rglob("*.py"))
    }


def _load_package_modules(root: Path, pkg_name: str, mod_names: tuple[str, ...]) -> dict[str, ModuleType]:
    loaded: dict[str, ModuleType] = {}
    root_str = str(root)
    sys.path.insert(0, root_str)
    try:
        for mod_name in mod_names:
            full = f"{pkg_name}.{mod_name}"
            sys.modules.pop(full, None)
        sys.modules.pop(pkg_name, None)
        for mod_name in mod_names:
            full = f"{pkg_name}.{mod_name}"
            loaded[mod_name] = __import__(full, fromlist=["*"])
        return loaded
    finally:
        if root_str in sys.path:
            sys.path.remove(root_str)


def test_subset_only_collapse_preserves_base_and_rich_siblings(tmp_path: Path) -> None:
    pkg = tmp_path / "demo_subset"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    events_py = pkg / "events.py"
    events_py.write_text(
        '''from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BaseEvent:
    source: str = "sys"

    def priority(self) -> int:
        return 1


@dataclass(frozen=True)
class ClickEvent(BaseEvent):
    x: int = 0

    def priority(self) -> int:
        return 5


@dataclass(frozen=True)
class KeyEvent(BaseEvent):
    key: str = ""


@dataclass(frozen=True)
class RichAuditEvent(BaseEvent):
    payload: str = ""

    def describe(self) -> str:
        return f"audit:{self.source}:{self.payload}"
''',
        encoding="utf-8",
    )
    use_py = pkg / "use.py"
    use_py.write_text(
        '''from __future__ import annotations

from demo_subset.events import BaseEvent, ClickEvent, KeyEvent, RichAuditEvent


def make_all() -> tuple[ClickEvent | KeyEvent, ClickEvent | KeyEvent, RichAuditEvent]:
    return (
        ClickEvent(source="ui", x=42),
        KeyEvent(source="kbd", key="enter"),
        RichAuditEvent(source="sec", payload="ok"),
    )


def classify(ev: BaseEvent) -> str:
    if isinstance(ev, ClickEvent):
        return f"click:{ev.x}:{ev.priority()}"
    if isinstance(ev, (ClickEvent, KeyEvent)):
        return f"thin:{ev.key}:{ev.priority()}"
    return f"rich:{ev.priority()}"
''',
        encoding="utf-8",
    )

    op = CollapseStatefulLeavesToEnumOperation(
        target=SourceRewriteTarget(file_path=str(events_py), qualname="BaseEvent"),
        subclasses=(
            SourceRewriteTarget(file_path=str(events_py), qualname="ClickEvent"),
            SourceRewriteTarget(file_path=str(events_py), qualname="KeyEvent"),
        ),
    )
    after = _apply_op(tmp_path, op)

    events_after = after["demo_subset/events.py"]
    assert "class BaseEvent:" in events_after
    assert "class RichAuditEvent(BaseEvent):" in events_after
    assert "class BaseEventKind(Enum):" in events_after
    assert "class BaseEventVariant(BaseEvent):" in events_after
    assert "kw_only=True" in events_after
    assert "class ClickEvent(" not in events_after
    assert "class KeyEvent(" not in events_after

    mods = _load_package_modules(tmp_path, "demo_subset", ("events", "use"))
    c, k, r = mods["use"].make_all()
    assert isinstance(c, mods["events"].BaseEvent)
    assert isinstance(c, mods["events"].BaseEventVariant)
    assert isinstance(k, mods["events"].BaseEventVariant)
    assert isinstance(r, mods["events"].BaseEvent)
    assert not isinstance(r, mods["events"].BaseEventVariant)
    assert mods["use"].classify(c) == "click:42:5"
    assert mods["use"].classify(k) == "thin:enter:1"
    assert mods["use"].classify(r) == "rich:1"
    assert r.describe() == "audit:sec:ok"


def test_full_family_collapse_lifts_trivial_constant_return_methods_and_properties(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "demo_triv"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    shapes_py = pkg / "shapes.py"
    shapes_py.write_text(
        '''from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Shape:
    name: str


@dataclass(frozen=True)
class Circle(Shape):
    radius: float

    @property
    def tag(self) -> str:
        return "circle"

    def sides(self) -> int:
        return 0


@dataclass(frozen=True)
class Square(Shape):
    side: float

    @property
    def tag(self) -> str:
        return "square"

    def sides(self) -> int:
        return 4
''',
        encoding="utf-8",
    )
    caller_py = pkg / "caller.py"
    caller_py.write_text(
        '''from __future__ import annotations

from demo_triv.shapes import Circle, Square


def run() -> tuple[tuple[str, int], tuple[str, int]]:
    c = Circle("c", 2.5)
    s = Square("s", 3.0)
    return (c.tag, c.sides()), (s.tag, s.sides())
''',
        encoding="utf-8",
    )

    op = CollapseStatefulLeavesToEnumOperation(
        target=SourceRewriteTarget(file_path=str(shapes_py), qualname="Shape"),
    )
    after = _apply_op(tmp_path, op)
    shapes_after = after["demo_triv/shapes.py"]
    assert "class ShapeKind(Enum):" in shapes_after
    assert "class Circle(" not in shapes_after
    assert "class Square(" not in shapes_after

    mods = _load_package_modules(tmp_path, "demo_triv", ("shapes", "caller"))
    assert mods["caller"].run() == (("circle", 0), ("square", 4))


def test_parallel_merge_subsumed_allows_absorbable_optional_fields(tmp_path: Path) -> None:
    pkg = tmp_path / "dto_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "models.py").write_text(
        '''from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KeepDto:
    host: str
    port: int


@dataclass(frozen=True)
class DropOptDto:
    host: str
    port: int
    timeout: float = 5.0


@dataclass(frozen=True)
class DropReqDto:
    host: str
    port: int
    token: str


@dataclass(frozen=True)
class DropThreeOptDto:
    host: str
    port: int
    a: int = 1
    b: int = 2
    c: int = 3
''',
        encoding="utf-8",
    )
    idx = RepositoryQueryIndex.load(tmp_path)
    keep = idx.classes_by_fqn["dto_pkg.models.KeepDto"]
    drop_opt = idx.classes_by_fqn["dto_pkg.models.DropOptDto"]
    drop_req = idx.classes_by_fqn["dto_pkg.models.DropReqDto"]
    drop_three = idx.classes_by_fqn["dto_pkg.models.DropThreeOptDto"]

    assert _is_parallel_merge_subsumed(idx, keep, drop_opt, frozenset())
    assert not _is_parallel_merge_subsumed(idx, keep, drop_req, frozenset())
    assert not _is_parallel_merge_subsumed(idx, keep, drop_three, frozenset())


def test_default_excluded_dead_modules_and_subtree_override() -> None:
    assert _is_default_excluded_dead_module("hatch_build.py", ())
    assert _is_default_excluded_dead_module("setup.py", ())
    assert _is_default_excluded_dead_module("tests/conftest.py", ())
    assert _is_default_excluded_dead_module("docs/examples/sample.py", ())
    assert _is_default_excluded_dead_module("examples/demo.py", ())
    assert _is_default_excluded_dead_module("benchmarks/bench.py", ())
    assert _is_default_excluded_dead_module("tools/check.py", ())

    # Explicitly targeted subtrees override the default exclusion
    assert not _is_default_excluded_dead_module("docs/examples/sample.py", ("docs",))
    assert not _is_default_excluded_dead_module("tools/check.py", ("tools/check.py",))
    assert not _is_default_excluded_dead_module("hatch_build.py", ("hatch_build.py",))

    # Normal production modules are never excluded
    assert not _is_default_excluded_dead_module("nominal_refactor_advisor/orphan.py", ())
