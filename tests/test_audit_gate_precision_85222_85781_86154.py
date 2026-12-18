"""Regression tests for #nra 85222, 85781, and 86154."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.detectors._anti_cheat_seals import (
    SingleOwnerPassthroughFacadeDetector,
)
from nominal_refactor_advisor.diff_base import (
    _build_partial_family_sweep_callouts,
    _HeadClassFamilyIndexHolder,
)
from nominal_refactor_advisor.diff_compression_gate import (
    ChangedCodeSizeDelta,
    detect_uncompressed_hierarchy_split,
)
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.models import SourceLocation
from nominal_refactor_advisor.patterns import PatternId


def _module_set(tmp_path: Path, files: dict[str, str]) -> ParsedModuleSet:
    mods: list[ParsedModule] = []
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        tree = ast.parse(content, filename=str(path))
        mod_name = ".".join(path.relative_to(tmp_path).with_suffix("").parts)
        mods.append(ParsedModule(path=path, module_name=mod_name, source=content, module=tree))
    return ParsedModuleSet.of(mods)


def test_85222_computational_owner_consumer_is_not_passthrough_facade(tmp_path: Path) -> None:
    module_set = _module_set(
        tmp_path,
        {
            "loss.py": (
                "class ModelCore:\n"
                "    def predict(self, x: float) -> float:\n"
                "        return x * 2.0\n"
                "    def weight(self) -> float:\n"
                "        return 0.5\n\n"
                "class TimeSenseLoss:\n"
                "    def __init__(self, core: ModelCore) -> None:\n"
                "        self._core = core\n"
                "    def compute(self, x: float, target: float) -> float:\n"
                "        pred = self._core.predict(x)\n"
                "        diff = pred - target\n"
                "        return diff * diff * self._core.weight()\n"
                "    def gradient(self, x: float, target: float) -> float:\n"
                "        pred = self._core.predict(x)\n"
                "        scale = 2.0 * self._core.weight()\n"
                "        return scale * (pred - target)\n\n"
                "def run_loss(core: ModelCore) -> float:\n"
                "    return TimeSenseLoss(core).compute(1.0, 2.0)\n"
            )
        },
    )
    findings = SingleOwnerPassthroughFacadeDetector().detect_focused_report_scope(
        module_set, DetectorConfig(), lambda _p: True
    )
    assert findings == []


def test_85781_uncompressed_hierarchy_split_requires_family_or_file_provenance(
    tmp_path: Path,
) -> None:
    module_set = _module_set(
        tmp_path,
        {
            "pkg/new_feature.py": "class BrandNewProtocol:\n    def run(self) -> int:\n        return 1\n",
            "pkg/unrelated_old.py": "class OldHelper:\n    def help(self) -> int:\n        return 2\n",
        },
    )
    class_index = _HeadClassFamilyIndexHolder(module_set).index()
    size_delta = ChangedCodeSizeDelta(
        class_delta=1,
        loc_delta=30,
        ast_node_delta=70,
        added_classes=(("pkg/new_feature.py", "BrandNewProtocol", 1),),
    )
    from nominal_refactor_advisor.models import (
        CapabilityTag,
        EmptyFindingMetrics,
        ObservationTag,
        RefactorFinding,
    )

    def _low_mdl_finding(rel_file: str, symbol: str) -> RefactorFinding:
        return RefactorFinding(
            pattern_id=PatternId.SINGLE_CONSUMER_MIXIN,
            title="Single-consumer mixin",
            why="test",
            capability_gap="test",
            relation_context="test",
            capability_tags=(CapabilityTag.NOMINAL_IDENTITY,),
            observation_tags=(ObservationTag.MRO_HIERARCHY,),
            detector_id="single_consumer_mixin",
            summary="test",
            evidence=(SourceLocation(str(tmp_path / rel_file), 1, symbol),),
            metrics=EmptyFindingMetrics(),
        )

    unrelated_cleared = _low_mdl_finding("pkg/unrelated_old.py", "OldHelper")
    assert (
        detect_uncompressed_hierarchy_split(
            size_delta,
            (unrelated_cleared,),
            provenance=(class_index, tmp_path),
        )
        is None
    )

    same_file_cleared = _low_mdl_finding("pkg/new_feature.py", "BrandNewProtocol")
    record = detect_uncompressed_hierarchy_split(
        size_delta,
        (same_file_cleared,),
        provenance=(class_index, tmp_path),
    )
    assert record is not None
    assert record.symbol == "BrandNewProtocol"


def test_86154_base_binding_fix_does_not_block_already_conforming_subclasses(
    tmp_path: Path,
) -> None:
    base_src = (
        "class BaseModule:\n"
        "    def collect(cls) -> str:\n"
        "        return 'base'\n\n"
        "class SubA(BaseModule):\n"
        "    @classmethod\n"
        "    def collect(cls) -> str:\n"
        "        return 'a'\n\n"
        "class SubB(BaseModule):\n"
        "    @classmethod\n"
        "    def collect(cls) -> str:\n"
        "        return 'b'\n\n"
        "class SubC(BaseModule):\n"
        "    @classmethod\n"
        "    def collect(cls) -> str:\n"
        "        return 'c'\n"
    )
    head_src = (
        "class BaseModule:\n"
        "    @classmethod\n"
        "    def collect(cls) -> str:\n"
        "        return 'base'\n\n"
        "class SubA(BaseModule):\n"
        "    @classmethod\n"
        "    def collect(cls) -> str:\n"
        "        return 'a'\n\n"
        "class SubB(BaseModule):\n"
        "    @classmethod\n"
        "    def collect(cls) -> str:\n"
        "        return 'b'\n\n"
        "class SubC(BaseModule):\n"
        "    @classmethod\n"
        "    def collect(cls) -> str:\n"
        "        return 'c'\n"
    )
    base_root = tmp_path / "base"
    head_root = tmp_path / "head"
    base_mods = _module_set(base_root, {"mod.py": base_src})
    head_mods = _module_set(head_root, {"mod.py": head_src})
    # Align base module path with head_root so _base_class_method_binding_kinds resolves the same file
    aligned_base = ParsedModuleSet.of(
        [
            ParsedModule(
                path=head_root / "mod.py",
                module_name="mod",
                source=base_src,
                module=ast.parse(base_src, filename=str(head_root / "mod.py")),
            )
        ]
    )
    holder = _HeadClassFamilyIndexHolder(head_mods)
    callouts = _build_partial_family_sweep_callouts(
        head_mods,
        aligned_base,
        repo_root=head_root,
        changed_lines_by_file={"mod.py": frozenset({2, 3})},
        whole_files=frozenset(),
        changed_file_set=frozenset({"mod.py"}),
        class_index_holder=holder,
    )
    assert callouts == ()

    # Meanwhile, a non-conforming subclass (still instance method) must still be called out.
    mismatched_head = head_src.replace(
        "class SubC(BaseModule):\n    @classmethod\n    def collect(cls) -> str:",
        "class SubC(BaseModule):\n    def collect(self) -> str:",
    )
    mismatched_root = tmp_path / "mismatched"
    mismatched_mods = _module_set(mismatched_root, {"mod.py": mismatched_head})
    aligned_base_2 = ParsedModuleSet.of(
        [
            ParsedModule(
                path=mismatched_root / "mod.py",
                module_name="mod",
                source=base_src,
                module=ast.parse(base_src, filename=str(mismatched_root / "mod.py")),
            )
        ]
    )
    mismatched_callouts = _build_partial_family_sweep_callouts(
        mismatched_mods,
        aligned_base_2,
        repo_root=mismatched_root,
        changed_lines_by_file={"mod.py": frozenset({2, 3})},
        whole_files=frozenset(),
        changed_file_set=frozenset({"mod.py"}),
        class_index_holder=_HeadClassFamilyIndexHolder(mismatched_mods),
    )
    from nominal_refactor_advisor.diff_base import PartialFamilySweepCallout

    assert len(mismatched_callouts) == 1
    callout = mismatched_callouts[0]
    assert isinstance(callout, PartialFamilySweepCallout)
    assert len(callout.untouched_defining) == 1
    assert "SubC" in callout.untouched_defining[0]
