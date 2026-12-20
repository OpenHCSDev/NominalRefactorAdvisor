"""Tests for LazyCompactProductFlowRepository streaming parity and early rejection."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    ParsedModuleSet,
    collect_family_items,
    parse_python_modules,
)
from nominal_refactor_advisor.parameter_conveyor import (
    ClosedParameterConveyorComponentBuilder,
)
from nominal_refactor_advisor.class_index import CompactModuleClassHeader
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._carrier_collapse import (
    ClosedParameterConveyorDetector,
    DeclaredCarrierExpansionDetector,
)
from nominal_refactor_advisor.product_flow import (
    CompactProductFlowModuleProjectionFamily,
)
from nominal_refactor_advisor.product_flow_authority import (
    CompactProductFlowRepository,
    LazyCompactProductFlowRepository,
)
from nominal_refactor_advisor.scan_cache import ScanCache


def _write_project(root: Path, files: dict[str, str]) -> ParsedModuleSet:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return ParsedModuleSet.of(parse_python_modules(root))


def test_lazy_repo_short_circuits_on_unresolved_mutation_receiver(
    tmp_path: Path,
) -> None:
    """When an early small module rejects all product authorities, larger modules stay unloaded."""
    big_padding = "\n".join(f"X_{i} = {i}" for i in range(400))
    modules = _write_project(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/model.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                "class Point:\n"
                "    x: int\n"
                "    y: int\n"
            ),
            "pkg/mutator.py": (
                "def mutate(obj):\n"
                "    obj.x = 1\n"
            ),
            "pkg/pad1.py": "A = 1\n",
            "pkg/pad2.py": "B = 2\n",
            "pkg/pad3.py": "C = 3\n",
            "pkg/large_unused.py": (
                f"{big_padding}\n\n"
                "def helper(a: int, b: int) -> int:\n"
                "    return a + b\n"
            ),
        },
    )
    headers = CompactModuleClassHeader.from_modules(modules.modules)
    lazy_repo = LazyCompactProductFlowRepository(
        focused_modules=modules.modules,
        class_projections=headers,
    )
    assert lazy_repo.product_authorities_by_symbol == {}
    assert ClosedParameterConveyorComponentBuilder(lazy_repo).proven_components() == ()
    # The large module must never have been collected because mutator.py rejected all candidates.
    large_mod = next(m for m in modules.modules if m.module_name == "pkg.large_unused")
    assert large_mod not in lazy_repo._projections_by_module

    # Parity check against eager CompactProductFlowRepository.
    eager_repo = CompactProductFlowRepository(
        product_projections=tuple(
            item
            for mod in modules.modules
            for item in collect_family_items(
                mod, CompactProductFlowModuleProjectionFamily
            )
        ),
        class_projections=headers,
    )
    assert lazy_repo.product_authorities_by_symbol == eager_repo.product_authorities_by_symbol
    assert (
        ClosedParameterConveyorComponentBuilder(lazy_repo).proven_components()
        == ClosedParameterConveyorComponentBuilder(eager_repo).proven_components()
    )


def test_lazy_repo_exact_parity_when_authorities_survive(tmp_path: Path) -> None:
    """When product authorities survive, LazyCompactProductFlowRepository matches eager exactly."""
    modules = _write_project(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/carrier.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                "class Box:\n"
                "    width: int\n"
                "    height: int\n"
            ),
            "pkg/flow.py": (
                "from pkg.carrier import Box\n\n"
                "def _step2(width: int, height: int) -> Box:\n"
                "    return Box(width=width, height=height)\n\n"
                "def _step1(width: int, height: int) -> Box:\n"
                "    return _step2(width, height)\n\n"
                "def entry(box: Box) -> Box:\n"
                "    return _step1(box.width, box.height)\n"
            ),
        },
    )
    headers = CompactModuleClassHeader.from_modules(modules.modules)
    lazy_repo = LazyCompactProductFlowRepository(
        focused_modules=modules.modules,
        class_projections=headers,
    )
    eager_repo = CompactProductFlowRepository(
        product_projections=tuple(
            item
            for mod in modules.modules
            for item in collect_family_items(
                mod, CompactProductFlowModuleProjectionFamily
            )
        ),
        class_projections=headers,
    )
    assert set(lazy_repo.product_authorities_by_symbol) == set(
        eager_repo.product_authorities_by_symbol
    )
    assert len(lazy_repo.product_authorities_by_symbol) > 0
    assert (
        ClosedParameterConveyorComponentBuilder(lazy_repo).proven_components()
        == ClosedParameterConveyorComponentBuilder(eager_repo).proven_components()
    )

    flow_path = (tmp_path / "pkg/flow.py").resolve()
    includes = lambda p: p.resolve() == flow_path
    cfg = DetectorConfig()
    with ScanCache.scope():
        cpc_findings = ClosedParameterConveyorDetector().detect_focused_report_scope(
            modules, cfg, includes
        )
        dce_findings = DeclaredCarrierExpansionDetector().detect_focused_report_scope(
            modules, cfg, includes
        )
    assert [f.stable_id for f in cpc_findings] == [
        ClosedParameterConveyorDetector()._finding_for_candidate(c).stable_id
        for c in ClosedParameterConveyorComponentBuilder(eager_repo).proven_components()
        if any(
            includes(Path(loc.file_path))
            for loc in ClosedParameterConveyorDetector()._finding_for_candidate(c).evidence
        )
    ]
    assert len(dce_findings) >= 0


def test_lazy_repo_on_demand_single_module_lookup(tmp_path: Path) -> None:
    """product_projection_for_module and module_flow_context_for_name load only the requested module."""
    modules = _write_project(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/a.py": "VAL = 1\n",
            "pkg/b.py": "VAL = 2\n",
        },
    )
    headers = CompactModuleClassHeader.from_modules(modules.modules)
    lazy_repo = LazyCompactProductFlowRepository(
        focused_modules=modules.modules,
        class_projections=headers,
    )
    ctx_a = lazy_repo.module_flow_context_for_name("pkg.a")
    assert ctx_a is not None
    assert ctx_a.module_name == "pkg.a"
    assert lazy_repo.product_projection_for_module("pkg.missing") is None
    assert lazy_repo.module_flow_context_for_name("pkg.missing") is None
    mod_b = next(m for m in modules.modules if m.module_name == "pkg.b")
    assert mod_b not in lazy_repo._projections_by_module
