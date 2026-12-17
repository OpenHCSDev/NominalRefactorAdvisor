"""Tests for scoping sibling-coverage checks to declaring subfamilies (81470)."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.diff_base import (
    _HeadClassFamilyIndexHolder,
    _build_partial_family_sweep_callouts,
)


def _callouts_for(
    tmp_path: Path,
    source: str,
    changed_lines: frozenset[int],
) -> tuple[object, ...]:
    pkg = tmp_path / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    src_file = pkg / "runs.py"
    src_file.write_text(source, encoding="utf-8")
    parsed = parse_python_modules(tmp_path)
    return _build_partial_family_sweep_callouts(
        parsed,
        parsed,
        repo_root=tmp_path,
        changed_lines_by_file={"pkg/runs.py": changed_lines},
        whole_files=frozenset(),
        changed_file_set=frozenset({"pkg/runs.py"}),
        class_index_holder=_HeadClassFamilyIndexHolder(parsed),
    )


def _line_of(source: str, needle: str) -> int:
    for idx, line in enumerate(source.splitlines(), start=1):
        if needle in line:
            return idx
    raise AssertionError(f"Needle not found: {needle!r}")


_SUBFAMILY_SOURCE = """\
from abc import ABC, abstractmethod


class Stage3AuxiliaryRun(ABC):
    def accumulated_step_fields(self) -> tuple[str, ...]:
        return ()

    @abstractmethod
    def config_record(self) -> dict[str, object]: ...


class ZoneAlignerRun(Stage3AuxiliaryRun):
    def observe_step(self, layer_states: list[int]) -> int:
        return 0


class ActiveZoneAlignerRun(ZoneAlignerRun):
    def config_record(self) -> dict[str, object]:
        return {"kind": "zone"}

    def observe_step(self, layer_states: list[int]) -> int:
        return sum(layer_states)


class WarmupZoneAlignerRun(ZoneAlignerRun):
    def config_record(self) -> dict[str, object]:
        return {"kind": "zone_warmup"}

    def observe_step(self, layer_states: list[int]) -> int:
        return sum(layer_states) + 1


class NullZoneAlignerRun(ZoneAlignerRun):
    def config_record(self) -> dict[str, object]:
        return {"kind": "zone_null"}

    def observe_step(self, layer_states: list[int]) -> int:
        return 0


class LoopContractionRun(Stage3AuxiliaryRun):
    def observe_step(self, device: str) -> int:
        return 0


class ActiveLoopContractionRun(LoopContractionRun):
    def config_record(self) -> dict[str, object]:
        return {"kind": "loop"}

    def observe_step(self, device: str) -> int:
        return len(device)


class NullLoopContractionRun(LoopContractionRun):
    def config_record(self) -> dict[str, object]:
        return {"kind": "loop_null"}

    def observe_step(self, device: str) -> int:
        return 0


class ActivationPathQuizRun(Stage3AuxiliaryRun):
    def config_record(self) -> dict[str, object]:
        return {"kind": "quiz"}
"""


def test_independent_subfamilies_do_not_smear_method_to_shared_root(tmp_path: Path) -> None:
    """Editing observe_step across all members of two independent subfamilies must not
    demand observe_step on unrelated siblings of Stage3AuxiliaryRun."""
    changed = frozenset(
        {
            _line_of(_SUBFAMILY_SOURCE, "return sum(layer_states)"),
            _line_of(_SUBFAMILY_SOURCE, "return sum(layer_states) + 1"),
            _line_of(_SUBFAMILY_SOURCE, 'return {"kind": "zone_null"}') + 3,
            _line_of(_SUBFAMILY_SOURCE, "return len(device)"),
            _line_of(_SUBFAMILY_SOURCE, 'return {"kind": "loop_null"}') + 3,
        }
    )
    callouts = _callouts_for(tmp_path, _SUBFAMILY_SOURCE, changed)
    assert callouts == (), f"Expected no callouts, got: {callouts}"


def test_partial_sweep_within_declaring_subfamily_still_flags(tmp_path: Path) -> None:
    """Editing 2 of 3 concrete subclasses under ZoneAlignerRun still flags
    NullZoneAlignerRun under ZoneAlignerRun, without flagging Stage3AuxiliaryRun."""
    changed = frozenset(
        {
            _line_of(_SUBFAMILY_SOURCE, "return sum(layer_states)"),
            _line_of(_SUBFAMILY_SOURCE, "return sum(layer_states) + 1"),
        }
    )
    callouts = _callouts_for(tmp_path, _SUBFAMILY_SOURCE, changed)
    bases = [c.base_name for c in callouts]  # type: ignore[attr-defined]
    assert bases == ["ZoneAlignerRun"], f"Expected only ZoneAlignerRun, got: {bases}"


def test_direct_unhooked_leaf_siblings_still_flag_shared_root(tmp_path: Path) -> None:
    """Direct leaf subclasses sharing an unhooked method name with no intermediate
    declaring subfamily base still flag untouched siblings under the shared root."""
    src = """\
from abc import ABC


class Root(ABC):
    pass


class LeafA(Root):
    def helper(self) -> int:
        return 1


class LeafB(Root):
    def helper(self) -> int:
        return 2


class LeafC(Root):
    def helper(self) -> int:
        return 3
"""
    changed = frozenset(
        {
            _line_of(src, "return 1"),
            _line_of(src, "return 2"),
        }
    )
    callouts = _callouts_for(tmp_path, src, changed)
    bases = [c.base_name for c in callouts]  # type: ignore[attr-defined]
    assert bases == ["Root"], f"Expected Root partial-sweep callout, got: {bases}"
