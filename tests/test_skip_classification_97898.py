from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod_cli import (
    SkippedCodemodGroup,
    SkippedCodemodStep,
    _qualified_rewrite_target,
)
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.classitis_codemods import (
    CollapseStatefulLeavesToEnumOperation,
)
from nominal_refactor_advisor.refactors.collapse_mixin import (
    CollapseSingleConsumerMixinOperation,
)
from nominal_refactor_advisor.refactors.collapse_protocol import (
    CollapseProtocolOperation,
)
from nominal_refactor_advisor.refactors.collapse_wrapper import (
    CollapseSingleCallerWrapperOperation,
)


def _snapshot_pkg(
    tmp_path: Path, files: dict[str, str]
) -> tuple[CodemodSourceSnapshot, Path]:
    pkg = tmp_path / "pkg"
    sources: dict[str, str] = {str(pkg / "__init__.py"): ""}
    for rel, content in files.items():
        sources[str(pkg / rel)] = content
    return CodemodSourceSnapshot.from_source_mapping(sources, analysis_roots=(tmp_path,)), pkg


def _assert_source_overhaul(exc: NeedsInput, *, verb: str, needle: str) -> None:
    assert needle in str(exc), f"Expected {needle!r} in {exc!r}"
    assert exc.needs == (NeededInput.SOURCE_CHANGE,)
    step = SkippedCodemodStep(
        step_index=0,
        verb_name=verb,
        error_type=type(exc).__name__,
        error=str(exc),
        needed_inputs=exc.needs,
    )
    groups = SkippedCodemodGroup.group_steps((step,))
    assert len(groups) == 1
    assert groups[0].bucket == "source_overhaul"
    assert groups[0].supplied_by == "target repository source overhaul"


def test_collapse_phantom_abc_wrapper_self_reference_classifies_as_source_change_97898(
    tmp_path: Path,
) -> None:
    snapshot, pkg = _snapshot_pkg(
        tmp_path,
        {
            "shards.py": (
                "from typing import Protocol\n\n"
                "class ShardHandle(Protocol):\n"
                "    def read(self) -> bytes: ...\n"
                "    def keys(self) -> tuple[str, ...]: ...\n\n"
                "class ShardSet:\n"
                "    def __init__(self, handles: tuple[ShardHandle, ...]) -> None:\n"
                "        self._handles: tuple[ShardHandle, ...] = handles\n\n"
                "    def read(self) -> bytes:\n"
                "        return b''.join(h.read() for h in self._handles)\n\n"
                "    def keys(self) -> tuple[str, ...]:\n"
                "        return tuple(k for h in self._handles for k in h.keys())\n"
            ),
        },
    )
    shards_py = str(pkg / "shards.py")
    op = CollapseProtocolOperation(
        target=_qualified_rewrite_target(shards_py, "ShardHandle"),
    )
    with pytest.raises(NeedsInput) as exc_info:
        op.source_edits_from_snapshot(snapshot)
    _assert_source_overhaul(
        exc_info.value,
        verb="collapse-phantom-abc",
        needle="self-referential",
    )


def test_collapse_single_caller_wrapper_external_ref_classifies_as_source_change_97898(
    tmp_path: Path,
) -> None:
    snapshot, pkg = _snapshot_pkg(
        tmp_path,
        {
            "wrap.py": (
                "class RetryContext:\n"
                "    def __init__(self, limit: int) -> None:\n"
                "        self.limit = limit\n\n"
                "def build() -> RetryContext:\n"
                "    return RetryContext(3)\n\n"
                "REGISTERED = (RetryContext,)\n"
            ),
        },
    )
    op = CollapseSingleCallerWrapperOperation(
        target=_qualified_rewrite_target(str(pkg / "wrap.py"), "RetryContext"),
    )
    with pytest.raises(NeedsInput) as exc_info:
        op.source_edits_from_snapshot(snapshot)
    _assert_source_overhaul(
        exc_info.value,
        verb="collapse-single-caller-wrapper",
        needle="referenced outside its sole construction",
    )


def test_collapse_mixin_runtime_value_ref_classifies_as_source_change_97898(
    tmp_path: Path,
) -> None:
    snapshot, pkg = _snapshot_pkg(
        tmp_path,
        {
            "mix.py": (
                "class TelemetryMixin:\n"
                "    def tag(self) -> str:\n"
                "        return 'ok'\n\n"
                "class Step(TelemetryMixin):\n"
                "    pass\n\n"
                "RUNTIME_REF = TelemetryMixin\n"
            ),
        },
    )
    mix_py = str(pkg / "mix.py")
    op = CollapseSingleConsumerMixinOperation(
        target=_qualified_rewrite_target(mix_py, "TelemetryMixin"),
    )
    with pytest.raises(NeedsInput) as exc_info:
        op.source_edits_from_snapshot(snapshot)
    _assert_source_overhaul(
        exc_info.value,
        verb="collapse-mixin",
        needle="referenced as a runtime value",
    )


def test_collapse_stateful_leaves_bare_runtime_ref_classifies_as_source_change_97898(
    tmp_path: Path,
) -> None:
    snapshot, pkg = _snapshot_pkg(
        tmp_path,
        {
            "leaves.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                "class Scene:\n"
                "    title: str\n\n"
                "@dataclass(frozen=True)\n"
                "class FirstScene(Scene):\n"
                "    weight: int = 1\n\n"
                "@dataclass(frozen=True)\n"
                "class SecondScene(Scene):\n"
                "    weight: int = 1\n\n"
                "def _use_scene() -> object:\n    return FirstScene.__name__\n"
            ),
        },
    )
    leaves_py = str(pkg / "leaves.py")
    op = CollapseStatefulLeavesToEnumOperation(
        target=_qualified_rewrite_target(leaves_py, "Scene"),
        subclasses=(
            _qualified_rewrite_target(leaves_py, "FirstScene"),
            _qualified_rewrite_target(leaves_py, "SecondScene"),
        ),
    )
    with pytest.raises(NeedsInput) as exc_info:
        op.source_edits_from_snapshot(snapshot)
    _assert_source_overhaul(
        exc_info.value,
        verb="collapse-stateful-leaves-to-enum",
        needle="bare runtime class reference",
    )
