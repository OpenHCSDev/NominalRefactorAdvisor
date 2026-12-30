"""Tests for graph-level refactor leverage (built on SourceModuleImportGraph,
CompactClassFamilyIndex, and SymbolDependencyGraph)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from nominal_refactor_advisor.ast_tools import ParsedModule, parse_python_modules
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.diff_base import DiffBaseReport
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query_verbs.boundary import BoundaryQueryVerb
from nominal_refactor_advisor.subgraph_leverage import (
    compute_co_relocation_clusters,
    compute_layer_hub_ranking,
    compute_seam_growth_comparisons,
    parse_layer_rule,
    partition_partial_class_survivors,
)
from nominal_refactor_advisor.symbol_graph import SymbolDependencyGraph


def _write_modules(root: Path, files: dict[str, str]) -> tuple[ParsedModule, ...]:
    for rel, code in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code, encoding="utf-8")
    return parse_python_modules(root).modules


def _make_finding(
    detector_id: str,
    file_path: str,
    symbol: str,
    *,
    line: int = 10,
    relation_context: str = "",
) -> RefactorFinding:
    return RefactorFinding(
        pattern_id=next(iter(PatternId)),
        detector_id=detector_id,
        title=f"{detector_id} on {symbol}",
        summary="summary",
        evidence=(SourceLocation(file_path=file_path, line=line, symbol=symbol),),
        why="why",
        capability_gap="fix it",
        relation_context=relation_context,
    )


def test_co_relocation_clusters_finds_closed_siblings_and_excludes_pinned(tmp_path: Path) -> None:
    base_root = tmp_path / "base"
    head_root = tmp_path / "head"

    base_mods = _write_modules(
        base_root,
        {
            "pkg/__init__.py": "",
            "pkg/kernel/__init__.py": "",
            "pkg/kernel/entry.py": "from pkg.pipeline.pinned import run_pinned\n",
            "pkg/pipeline/__init__.py": "",
            "pkg/pipeline/core_op.py": "def op(): return 1\n",
            "pkg/pipeline/sib_a.py": "from pkg.pipeline.core_op import op\n",
            "pkg/pipeline/sib_b.py": "from pkg.pipeline.sib_a import op\n",
            "pkg/pipeline/pinned.py": "from pkg.pipeline.core_op import op\ndef run_pinned(): return op()\n",
        },
    )

    head_mods = _write_modules(
        head_root,
        {
            "pkg/__init__.py": "",
            "pkg/kernel/__init__.py": "",
            "pkg/kernel/entry.py": "from pkg.pipeline.pinned import run_pinned\n",
            "pkg/array_pipeline/__init__.py": "",
            "pkg/array_pipeline/core_op.py": "def op(): return 1\n",
            "pkg/pipeline/__init__.py": "",
            "pkg/pipeline/sib_a.py": "from pkg.array_pipeline.core_op import op\n",
            "pkg/pipeline/sib_b.py": "from pkg.pipeline.sib_a import op\n",
            "pkg/pipeline/pinned.py": "from pkg.array_pipeline.core_op import op\ndef run_pinned(): return op()\n",
        },
    )

    clusters = compute_co_relocation_clusters(
        head_import_graph=SourceModuleImportGraph.of_modules(head_mods),
        base_import_graph=SourceModuleImportGraph.of_modules(base_mods),
        repo_root=head_root,
        changed_files=[
            "pkg/array_pipeline/__init__.py",
            "pkg/array_pipeline/core_op.py",
            "pkg/pipeline/sib_a.py",
            "pkg/pipeline/pinned.py",
        ],
    )
    assert len(clusters) == 1
    cluster = clusters[0]
    assert cluster.source_package == "pkg.pipeline"
    assert cluster.target_package == "pkg.array_pipeline"
    assert cluster.sibling_paths == ("pkg/pipeline/sib_a.py", "pkg/pipeline/sib_b.py")
    assert "pkg/pipeline/pinned.py" not in cluster.sibling_paths
    assert "relocate the whole" in cluster.headline()


def test_parse_layer_rule_and_hub_ranking_orders_keystone_above_leaf(tmp_path: Path) -> None:
    assert parse_layer_rule("L1 !-> L3") == ("L1", "L3")
    assert parse_layer_rule("pkg.kernel ->! pkg.array") == ("pkg.kernel", "pkg.array")
    with pytest.raises(ValueError):
        parse_layer_rule("L1 -> L3")

    mods = _write_modules(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/array/__init__.py": "",
            "pkg/array/ops.py": "def arr_op(): return 1\n",
            "pkg/array/io.py": "def arr_io(): return 2\n",
            "pkg/kernel/__init__.py": "",
            "pkg/kernel/hub.py": "from pkg.array.ops import arr_op\nfrom pkg.array.io import arr_io\ndef run_hub(): return arr_op() + arr_io()\n",
            "pkg/kernel/leaf.py": "from pkg.array.ops import arr_op\ndef run_leaf(): return arr_op()\n",
            "pkg/kernel/callable/a.py": "from pkg.kernel.hub import run_hub\ndef fa(): return run_hub()\n",
            "pkg/kernel/callable/b.py": "from pkg.kernel.callable.a import fa\ndef fb(): return fa()\n",
            "pkg/kernel/callable/c.py": "from pkg.kernel.hub import run_hub\ndef fc(): return run_hub()\n",
        },
    )

    sym_graph = SymbolDependencyGraph.from_parsed_modules(mods)
    hubs = compute_layer_hub_ranking(
        sym_graph,
        lower_prefixes=("pkg.kernel",),
        upper_prefixes=("pkg.array",),
        lower_label="L1",
        upper_label="L3",
    )
    assert len(hubs) == 2
    assert hubs[0].hub_module == "pkg.kernel.hub"
    assert hubs[0].direct_violation_count == 2
    assert hubs[0].downstream_module_count == 3
    assert hubs[0].collapsed_edges == 8
    assert "callable" in hubs[0].downstream_packages
    assert "collapses 8 downstream edge(s)" in hubs[0].headline()
    assert hubs[1].hub_module == "pkg.kernel.leaf"
    assert hubs[1].collapsed_edges == 1

    import argparse
    from nominal_refactor_advisor.query_index import RepositoryQueryIndex
    parser = argparse.ArgumentParser()
    BoundaryQueryVerb.configure_example_parser(parser)
    ns = parser.parse_args(["--layer-rule", "pkg.kernel !-> pkg.array"])
    qidx = RepositoryQueryIndex.load(tmp_path)
    out = BoundaryQueryVerb.execute(qidx, ns).text
    assert "HIGHEST-LEVERAGE HUBS (pkg.kernel !-> pkg.array; 2 violating hub(s)):" in out
    assert "pkg/kernel/hub.py" in out


def test_seam_growth_comparison_flags_adapter_hack_and_allows_clean_relocation(tmp_path: Path) -> None:
    base_root = tmp_path / "base"
    head_root = tmp_path / "head"

    base_mods = _write_modules(
        base_root,
        {
            "pkg/__init__.py": "",
            "pkg/array/__init__.py": "",
            "pkg/array/ops.py": "def compute(x): return x + 1\n",
            "pkg/kernel/__init__.py": "",
            "pkg/kernel/runner.py": "from pkg.array.ops import compute\n\nclass Runner:\n    def execute(self, x):\n        return compute(x)\n",
        },
    )

    head_mods = _write_modules(
        head_root,
        {
            "pkg/__init__.py": "",
            "pkg/array/__init__.py": "",
            "pkg/array/ops.py": "def compute(x): return x + 1\n",
            "pkg/kernel/__init__.py": "",
            "pkg/kernel/runner.py": (
                "from typing import Protocol\n\n"
                "class ComputePort(Protocol):\n"
                "    def compute(self, x): ...\n\n"
                "class Runner:\n"
                "    def __init__(self, port: ComputePort):\n"
                "        self.port = port\n"
                "    def execute(self, x):\n"
                "        return self.port.compute(x)\n"
                "    def run_hook(self, x):\n"
                "        return self.execute(x)\n"
            ),
        },
    )

    base_graph = SourceModuleImportGraph.of_modules(base_mods)
    head_graph = SourceModuleImportGraph.of_modules(head_mods)
    comps = compute_seam_growth_comparisons(
        head_modules=head_mods,
        base_modules=base_mods,
        head_import_graph=head_graph,
        base_import_graph=base_graph,
        repo_root=head_root,
        changed_files=["pkg/kernel/runner.py"],
    )
    assert len(comps) == 1
    assert comps[0].caller_path == "pkg/kernel/runner.py"
    assert comps[0].cut_edge_count == 1
    assert comps[0].added_seam_count >= 2
    assert "ComputePort" in comps[0].added_seam_names
    assert "relocating `pkg/kernel/runner.py` removes the edge(s) with 0 new seams." in comps[0].headline()

    clean_root = tmp_path / "clean"
    clean_mods = _write_modules(
        clean_root,
        {
            "pkg/__init__.py": "",
            "pkg/array/__init__.py": "",
            "pkg/array/ops.py": "def compute(x): return x + 1\n",
            "pkg/array/runner.py": "from pkg.array.ops import compute\n\nclass Runner:\n    def execute(self, x):\n        return compute(x)\n",
            "pkg/kernel/__init__.py": "",
        },
    )
    assert (
        compute_seam_growth_comparisons(
            head_modules=clean_mods,
            base_modules=base_mods,
            head_import_graph=SourceModuleImportGraph.of_modules(clean_mods),
            base_import_graph=base_graph,
            repo_root=clean_root,
            changed_files=["pkg/array/runner.py"],
        )
        == ()
    )


def test_partial_class_survivors_scoped_to_hierarchy_and_skips_unrelated_dtos(tmp_path: Path) -> None:
    mods = _write_modules(
        tmp_path,
        {
            "pkg/planner.py": (
                "class BasePlanner:\n    pass\n\n"
                "class PathPlanner(BasePlanner):\n    pass\n\n"
                "class GridPlanner(BasePlanner):\n    pass\n"
            ),
            "agent/dto/records.py": "class UnrelatedDTO:\n    pass\n\nclass AnotherDTO:\n    pass\n",
        },
    )

    gone = (_make_finding("misplaced_carrier_field", "pkg/planner.py", "PathPlanner.flag"),)
    unchanged = (
        _make_finding("misplaced_carrier_field", "pkg/planner.py", "GridPlanner.flag", line=20),
        _make_finding("misplaced_carrier_field", "agent/dto/records.py", "UnrelatedDTO.flag", line=5),
        _make_finding("misplaced_carrier_field", "agent/dto/records.py", "AnotherDTO.flag", line=12),
    )

    scoped, unrelated = partition_partial_class_survivors(
        unchanged_findings=unchanged,
        gone_findings=gone,
        changed_file_set=frozenset({"pkg/planner.py", "agent/dto/records.py"}),
        import_only_changed_files=frozenset(),
        head_import_graph=SourceModuleImportGraph.of_modules(mods),
        head_class_index=CompactClassFamilyIndex.from_modules(mods),
        repo_root=tmp_path,
    )
    assert len(scoped) == 1
    assert scoped[0].evidence[0].symbol == "GridPlanner.flag"
    assert unrelated == 2

    report = DiffBaseReport(
        base_ref="origin/main",
        base_commit="deadbeef",
        repo_root=str(tmp_path),
        changed_files=("pkg/planner.py", "agent/dto/records.py"),
        head_finding_count=3,
        base_finding_count=4,
        unchanged_count=3,
        new_findings=(),
        gone_findings=gone,
        head_seconds=0.1,
        base_seconds=0.1,
        total_seconds=0.2,
        inputs=cast(Any, None),
        partial_class_survivors=scoped,
        unrelated_class_survivor_count=unrelated,
    )
    md = report.format_markdown()
    assert "## PARTIAL CLASS FIX — REMAINING SIBLINGS IN TOUCHED FILES (1;" in md
    assert "Skipped 2 unrelated repo-wide survivor(s)" in md
