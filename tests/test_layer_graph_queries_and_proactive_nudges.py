"""Tests for `nra query imports`, `taint`, `clean-siblings`, and proactive StratumGraph nudges."""

from __future__ import annotations

import subprocess
from pathlib import Path

from nominal_refactor_advisor.analysis import DetectorConfig
from nominal_refactor_advisor.diff_base import run_diff_base_analysis
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy
from nominal_refactor_advisor.query import execute_query_with_index, parse_query_argv
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex


def run_query(argv: list[str]) -> QueryResult:
    verb_cls, args = parse_query_argv(argv)
    root = verb_cls.resolve_root(args)
    index = RepositoryQueryIndex.load(root, use_cache=False)
    return execute_query_with_index(index, verb_cls, args)
from nominal_refactor_advisor.subgraph_leverage import (
    compute_clean_siblings,
    compute_layer_import_edges,
    compute_transitive_taint,
)


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _build_layered_repo(tmp_path: Path, *, with_git: bool = False) -> Path:
    """Create a mini repo with L1_kernel, L2_mcp, and L3_array + orchestrator clean siblings."""

    _write(
        tmp_path / "pyproject.toml",
        """[project]
name = "demo"
version = "0.1.0"

[tool.nominal-refactor-advisor.strata.L1_kernel]
modules = ["demo.kernel"]
allows = []

[tool.nominal-refactor-advisor.strata.L2_mcp]
modules = ["demo.mcp"]
allows = ["L1_kernel"]

[tool.nominal-refactor-advisor.strata.L3_array]
modules = ["demo.array_pipeline"]
allows = ["L1_kernel", "L2_mcp"]
""",
    )
    _write(tmp_path / "demo/__init__.py", "")
    _write(tmp_path / "demo/kernel/__init__.py", "")
    _write(tmp_path / "demo/kernel/base.py", "class KernelBase: pass\n")

    # L3 array engine
    _write(tmp_path / "demo/array_pipeline/__init__.py", "")
    _write(tmp_path / "demo/array_pipeline/engine/__init__.py", "")
    _write(tmp_path / "demo/array_pipeline/engine/tensor.py", "class TensorOp: pass\n")

    # Orchestrator package inside array_pipeline: 4 clean siblings (0 engine edges) + 1 tainted
    _write(tmp_path / "demo/array_pipeline/orchestrator/__init__.py", "")
    _write(
        tmp_path / "demo/array_pipeline/orchestrator/edited.py",
        "from demo.kernel.base import KernelBase\nclass Edited(KernelBase): pass\n",
    )
    for name in ("step_a", "step_b", "step_c", "step_d"):
        _write(
            tmp_path / f"demo/array_pipeline/orchestrator/{name}.py",
            f"from demo.kernel.base import KernelBase\nclass {name.title()}(KernelBase): pass\n",
        )
    _write(
        tmp_path / "demo/array_pipeline/orchestrator/tainted_step.py",
        "from demo.array_pipeline.engine.tensor import TensorOp\nclass Tainted(TensorOp): pass\n",
    )

    # 2 bottleneck hubs in demo.shared that pull L3_array into 6 demo.mcp modules
    _write(tmp_path / "demo/shared/__init__.py", "")
    _write(
        tmp_path / "demo/shared/hub_one.py",
        "from demo.array_pipeline.engine.tensor import TensorOp\nHUB1 = TensorOp\n",
    )
    _write(
        tmp_path / "demo/shared/hub_two.py",
        "from demo.array_pipeline.engine.tensor import TensorOp\nHUB2 = TensorOp\n",
    )

    _write(tmp_path / "demo/mcp/__init__.py", "")
    for i in range(1, 5):
        _write(
            tmp_path / f"demo/mcp/handler_{i}.py",
            f"from demo.shared.hub_one import HUB1\nH{i} = HUB1\n",
        )
    for i in range(5, 7):
        _write(
            tmp_path / f"demo/mcp/handler_{i}.py",
            f"from demo.shared.hub_two import HUB2\nH{i} = HUB2\n",
        )
    _write(
        tmp_path / "demo/mcp/clean_handler.py",
        "from demo.kernel.base import KernelBase\nCLEAN = KernelBase\n",
    )

    if with_git:
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
        subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=tmp_path, check=True)
    return tmp_path


def test_query_imports_direct_and_transitive(tmp_path: Path) -> None:
    repo = _build_layered_repo(tmp_path)
    direct = run_query(
        ["imports", "--from", "L2_mcp", "--to", "L3_array", str(repo)]
    )
    assert direct.json_payload["count"] == 0

    trans = run_query(
        ["imports", "--from", "L2_mcp", "--to", "L3_array", "--transitive", str(repo)]
    )
    assert trans.json_payload["count"] == 6
    assert "demo.mcp.handler_1 -> demo.shared.hub_one -> demo.array_pipeline.engine.tensor" in trans.text


def test_query_taint_ranks_minimal_bottleneck_hubs(tmp_path: Path) -> None:
    repo = _build_layered_repo(tmp_path)
    result = run_query(
        ["taint", "--from", "L2_mcp", "--to", "L3_array", "--top-hubs", "5", str(repo)]
    )
    assert result.json_payload["tainted_count"] == 6
    hubs = result.json_payload["hubs"]
    assert [h["hub_module"] for h in hubs] == ["demo.shared.hub_one", "demo.shared.hub_two"]
    assert [h["exclusive_clear_count"] for h in hubs] == [4, 2]
    assert "These 2 hub(s) are the ONLY reason 6 file(s) in `L2_mcp` transitively depend on `L3_array`" in result.text


def test_query_clean_siblings_partitions_clean_vs_tainted(tmp_path: Path) -> None:
    repo = _build_layered_repo(tmp_path)
    result = run_query(
        [
            "clean-siblings",
            "demo.array_pipeline.orchestrator",
            "--avoid",
            "demo.array_pipeline.engine",
            "--target-stratum",
            "L1_kernel",
            str(repo),
        ]
    )
    clean = set(result.json_payload["clean_modules"])
    tainted = set(result.json_payload["tainted_modules"])
    assert "demo.array_pipeline.orchestrator.step_a" in clean
    assert "demo.array_pipeline.orchestrator.step_d" in clean
    assert tainted == {"demo.array_pipeline.orchestrator.tainted_step"}
    assert "nra move" in result.text
    assert "L1_kernel" in result.text


def test_diff_base_surfaces_proactive_taint_hubs_and_clean_siblings(tmp_path: Path) -> None:
    repo = _build_layered_repo(tmp_path, with_git=True)
    _write(
        repo / "pyproject.toml",
        """[project]
name = "demo"
version = "0.1.0"

[tool.nominal-refactor-advisor.strata.L1_kernel]
modules = ["demo.kernel"]
allows = []

[tool.nominal-refactor-advisor.strata.L2_mcp]
modules = ["demo.mcp"]
allows = ["L1_kernel"]

[tool.nominal-refactor-advisor.strata.L3_engine]
modules = ["demo.array_pipeline.engine"]
allows = ["L1_kernel"]

[tool.nominal-refactor-advisor.strata.L3_orch]
modules = ["demo.array_pipeline.orchestrator"]
allows = ["L1_kernel", "L3_engine"]
""",
    )
    subprocess.run(["git", "add", "pyproject.toml"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "strata"], cwd=repo, check=True)

    _write(
        repo / "demo/array_pipeline/orchestrator/edited.py",
        "from demo.kernel.base import KernelBase\nclass Edited(KernelBase):\n    x: int = 1\n",
    )
    _write(
        repo / "demo/mcp/handler_1.py",
        "from demo.shared.hub_one import HUB1\nH1 = HUB1\nY = 2\n",
    )

    report = run_diff_base_analysis(
        (repo,),
        base_ref="HEAD",
        config=DetectorConfig(),
        source_policy=PythonSourcePathPolicy(),
        cache_dir=None,
        use_parse_cache=False,
        analysis_workers=1,
        auto_context_root=True,
    )
    md = report.format_markdown()
    assert "## PROACTIVE CLEAN-SIBLING SUBGRAPHS" in md
    assert "4 sibling module(s) there already have 0" in md
    assert "## TRANSITIVE TAINT HUBS" in md
    assert "demo.shared.hub_one" in md
    assert "demo.shared.hub_two" in md


def test_pure_graph_helpers_handle_empty_and_direct_taint() -> None:
    upstream = {
        "a.x": ("b.y",),
        "b.y": (),
    }
    edges = compute_layer_import_edges(upstream, from_prefixes=("a",), to_prefixes=("b",))
    assert len(edges) == 1
    assert edges[0].render_edge_line() == "a.x -> b.y"

    taint = compute_transitive_taint(
        upstream,
        from_prefixes=("a",),
        to_prefixes=("b",),
        from_label="A",
        to_label="B",
    )
    assert taint.tainted_sources == ("a.x",)
    assert taint.hubs[0].hub_module == "a.x"

    clean = compute_clean_siblings(
        {"pkg.m1": (), "pkg.m2": ("forbid.z",), "forbid.z": ()},
        package_prefixes=("pkg",),
        avoid_prefixes=("forbid",),
        avoid_label="FORBID",
    )
    assert clean.clean_sibling_modules == ("pkg.m1",)
    assert clean.tainted_sibling_modules == ("pkg.m2",)
