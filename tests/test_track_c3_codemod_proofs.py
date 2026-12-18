"""Targeted tests for Track C Batch C3 (85308, 85878, 86078, 85915)."""

from __future__ import annotations

import pytest

from nominal_refactor_advisor.codemod import (
    CodemodSourceSnapshot,
    RefactorRecipe,
    SourceRewriteTarget,
)
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.refactors.class_base import HoistSharedBaseOperation
from nominal_refactor_advisor.refactors.class_overlap import CreateMixinOperation
from nominal_refactor_advisor.refactors.member_delete import DeleteClassMemberOperation
from nominal_refactor_advisor.refactors.module_move import RelocateSymbolsToNewModuleOperation


def _rewrites_by_path(sim) -> dict[str, str]:
    out: dict[str, list[str]] = {}
    for rw in sim.simulation.rewrites:
        out.setdefault(rw.file_path, []).append(rw.replacement_source)
    return {k: "\n".join(v) for k, v in out.items()}

def test_delete_member_supports_init_instance_field_and_blocks_reads_85308() -> None:
    snap = CodemodSourceSnapshot.from_source_mapping(
        {
            "pkg/__init__.py": "",
            "pkg/worker.py": """class Worker:
    def __init__(self, name: str) -> None:
        self.name = name
        self._unused_cache: dict[str, int] = {}

    def label(self) -> str:
        return self.name
""",
        }
    )
    op = DeleteClassMemberOperation(
        target=SourceRewriteTarget.for_symbol("pkg/worker.py", "Worker"),
        member_name="_unused_cache",
    )
    sim = RefactorRecipe(recipe_id="test-85308-ok", operations=(op,)).simulate(snap)
    updated = _rewrites_by_path(sim)["pkg/worker.py"]
    assert "_unused_cache" not in updated
    assert "self.name = name" in updated

    snap_read = CodemodSourceSnapshot.from_source_mapping(
        {
            "pkg/__init__.py": "",
            "pkg/worker.py": """class Worker:
    def __init__(self, name: str) -> None:
        self.name = name
        self._active_flag = True

    def is_active(self) -> bool:
        return self._active_flag
""",
        }
    )
    op_read = DeleteClassMemberOperation(
        target=SourceRewriteTarget.for_symbol("pkg/worker.py", "Worker"),
        member_name="_active_flag",
    )
    with pytest.raises(ValueError, match="every read of it gone first"):
        RefactorRecipe(recipe_id="test-85308-read", operations=(op_read,)).simulate(snap_read)


def test_extract_mixin_on_slotted_dataclass_with_same_module_type_alias_85878() -> None:
    snap = CodemodSourceSnapshot.from_source_mapping(
        {
            "pkg/__init__.py": "",
            "pkg/records.py": """from dataclasses import dataclass
from typing import TypeAlias

PayloadMap: TypeAlias = dict[str, int]

@dataclass(slots=True)
class AlphaRecord:
    payload: PayloadMap

    def total(self) -> int:
        return sum(self.payload.values())

@dataclass(slots=True)
class BetaRecord:
    payload: PayloadMap

    def total(self) -> int:
        return sum(self.payload.values())
""",
        }
    )
    op = CreateMixinOperation(
        target=SourceRewriteTarget(file_path="pkg/records.py", qualname="AlphaRecord"),
        member_names=("total",),
        mixin_name="TotalMixin",
        docstring="Shared total calculation.",
        composers=(
            SourceRewriteTarget(file_path="pkg/records.py", qualname="AlphaRecord"),
            SourceRewriteTarget(file_path="pkg/records.py", qualname="BetaRecord"),
        ),
        home_module=None,
    )
    sim = RefactorRecipe(recipe_id="test-85878", operations=(op,)).simulate(snap)
    updated = _rewrites_by_path(sim)["pkg/records.py"]
    assert "class TotalMixin:" in updated
    assert "class AlphaRecord(TotalMixin):" in updated
    assert "class BetaRecord(TotalMixin):" in updated


def test_hoist_shared_base_preserves_generic_specialization_86078() -> None:
    snap = CodemodSourceSnapshot.from_source_mapping(
        {
            "pkg/__init__.py": "",
            "pkg/probes.py": """from typing import Generic, TypeVar

RequestType = TypeVar("RequestType")

class BindingProbe(Generic[RequestType]):
    def probe(self, req: RequestType) -> RequestType:
        return req

class BaseHandler:
    pass

class AlphaHandler(BaseHandler, BindingProbe[RequestType]):
    pass

class BetaHandler(BaseHandler, BindingProbe[RequestType]):
    pass
""",
        }
    )
    op = HoistSharedBaseOperation(
        target=SourceRewriteTarget.for_symbol("pkg/probes.py", "BaseHandler"),
        hoisted_base=SourceRewriteTarget.for_symbol("pkg/probes.py", "BindingProbe"),
    )
    sim = RefactorRecipe(recipe_id="test-86078", operations=(op,)).simulate(snap)
    updated = _rewrites_by_path(sim)["pkg/probes.py"]
    assert "class BaseHandler(BindingProbe[RequestType]):" in updated
    assert "class AlphaHandler(BaseHandler):" in updated
    assert "class BetaHandler(BaseHandler):" in updated


def test_move_symbol_wires_registration_anchor_for_plain_subclasses_base_85915() -> None:
    snap = CodemodSourceSnapshot.from_source_mapping(
        {
            "pkg/__init__.py": "",
            "pkg/base.py": """class PluginBase:
    pass

def all_plugins() -> tuple[type[PluginBase], ...]:
    return tuple(PluginBase.__subclasses__())
""",
            "pkg/plugins.py": """from .base import PluginBase

class AlphaPlugin(PluginBase):
    pass

class BetaPlugin(PluginBase):
    pass
""",
        }
    )
    op = RelocateSymbolsToNewModuleOperation(
        target=SourceRewriteTarget(file_path="pkg/plugins.py"),
        destination_path="pkg/alpha_plugin.py",
        symbol_qualnames=("AlphaPlugin",),
        registration_anchors=("pkg/__init__.py",),
    )
    from nominal_refactor_advisor.codemod_preflight import CodemodPlanPreflightError

    with pytest.raises(CodemodPlanPreflightError, match=r"AlphaPlugin \(import-time class registration\)"):
        RefactorRecipe(recipe_id="test-85915", operations=(op,)).simulate(snap)
