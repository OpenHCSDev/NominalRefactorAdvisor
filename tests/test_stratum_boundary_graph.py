"""Tests for symbol-level dependency graph, stratum DAG contract, global min-cut
boundary planner (`nra boundary`), and escape-hatch enforcement (`TYPE_CHECKING`
stratum violations, co-location vs semantic cycles, and concrete->object/Any widening).
"""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import pytest

from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.detectors._stratum_boundary import (
    StratumBoundaryViolationDetector,
)
from nominal_refactor_advisor.diff_base import run_diff_base_analysis
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.nra_cli import _FastSubcommand
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.stratum_contract import StratumGraph
from nominal_refactor_advisor.symbol_graph import SymbolDependencyGraph


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


def test_stratum_graph_dag_validation_and_bounds() -> None:
    graph = StratumGraph.from_toml_table(
        Path("pyproject.toml"),
        {
            "L1_kernel": {
                "modules": ["pkg.kernel"],
                "allows": [],
                "forbid-external": ["numpy", "torch"],
            },
            "L2_plan": {
                "modules": ["pkg.plan"],
                "allows": ["L1_kernel"],
            },
            "L3_array": {
                "modules": ["pkg.array"],
                "allows": ["L2_plan"],
            },
            "L4_ui": {
                "modules": ["pkg.ui"],
                "allows": ["L1_kernel"],
            },
        }
    )
    assert graph.has_strata
    assert graph.allows("L3_array", "L1_kernel")
    assert graph.allows("L3_array", "L2_plan")
    assert not graph.allows("L1_kernel", "L3_array")
    assert not graph.allows("L4_ui", "L3_array")
    assert graph.violation_reason("pkg.kernel.core", "pkg.array.ops") is not None
    assert graph.violation_reason("pkg.kernel.core", "numpy.linalg") is not None
    assert graph.violation_reason("pkg.array.ops", "pkg.kernel.core") is None
    assert graph.violation_reason("pkg.array.ops", "numpy") is None

    with pytest.raises(ValueError, match="cycle"):
        StratumGraph.from_toml_table(
            Path("pyproject.toml"),
            {
                "A": {"modules": ["a"], "allows": ["B"]},
                "B": {"modules": ["b"], "allows": ["A"]},
            }
        )


def test_colocation_cycle_vs_true_semantic_cycle(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "pyproject.toml": '[project]\nname = "demo"\n',
            "demo/__init__.py": "",
            "demo/mod_a.py": (
                "from demo.mod_b import Mid\n\n"
                "class Low:\n"
                "    pass\n\n"
                "class High:\n"
                "    def run(self) -> Mid:\n"
                "        return Mid()\n"
            ),
            "demo/mod_b.py": (
                "from demo.mod_a import Low\n\n"
                "class Mid:\n"
                "    def base(self) -> Low:\n"
                "        return Low()\n"
            ),
        },
    )
    idx = RepositoryQueryIndex.load(tmp_path)
    sg = SymbolDependencyGraph.from_query_index(idx)
    coloc = sg.classify_file_scc(("demo.mod_a", "demo.mod_b"))
    assert coloc.is_colocation_only is True
    assert coloc.semantic_symbol_sccs == ()

    _write_files(
        tmp_path,
        {
            "demo/cyc_a.py": (
                "from demo.cyc_b import pong\n\n"
                "def ping(n: int) -> int:\n"
                "    return 0 if n <= 0 else pong(n - 1)\n"
            ),
            "demo/cyc_b.py": (
                "from demo.cyc_a import ping\n\n"
                "def pong(n: int) -> int:\n"
                "    return 0 if n <= 0 else ping(n - 1)\n"
            ),
        },
    )
    idx2 = RepositoryQueryIndex.load(tmp_path)
    sg2 = SymbolDependencyGraph.from_query_index(idx2)
    sem = sg2.classify_file_scc(("demo.cyc_a", "demo.cyc_b"))
    assert sem.is_colocation_only is False
    assert any(
        "demo.cyc_a.ping" in scc and "demo.cyc_b.pong" in scc
        for scc in sem.semantic_symbol_sccs
    )


def test_bridge_symbols_and_global_boundary_planner_min_cut(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_files(
        tmp_path,
        {
            "pyproject.toml": (
                '[project]\nname = "app"\n\n'
                "[tool.nominal-refactor-advisor.strata.L1_kernel]\n"
                'modules = ["app.kernel"]\n'
                "allows = []\n"
                'forbid-external = ["numpy"]\n\n'
                "[tool.nominal-refactor-advisor.strata.L3_array]\n"
                'modules = ["app.array"]\n'
                'allows = ["L1_kernel"]\n'
            ),
            "app/__init__.py": "",
            "app/kernel/__init__.py": "",
            "app/array/__init__.py": "",
            "app/kernel/pure_types.py": (
                "class PureId:\n    pass\n\n"
                "class PureSpec:\n    def id(self) -> PureId:\n        return PureId()\n"
            ),
            "app/kernel/mixed_config.py": (
                "import numpy as np\n"
                "from app.array.ops import ArrayOp\n\n"
                "class CleanA:\n    pass\n\n"
                "class CleanB:\n    pass\n\n"
                "class CleanC:\n    pass\n\n"
                "class ArrayBridgeConfig:\n"
                "    def build(self) -> ArrayOp:\n"
                "        _ = np\n"
                "        return ArrayOp()\n"
            ),
            "app/kernel/caller.py": (
                "from app.kernel.seam_mod import bottleneck\n\n"
                "def kernel_entry() -> object:\n"
                "    return bottleneck()\n"
            ),
            "app/kernel/seam_mod.py": (
                "from app.array.ops import ArrayOp\n\n"
                "def bottleneck() -> ArrayOp:\n"
                "    return ArrayOp()\n"
            ),
            "app/array/pure_helper.py": (
                "from app.kernel.pure_types import PureId\n\n"
                "class PureHelper:\n"
                "    def owner(self) -> PureId:\n"
                "        return PureId()\n"
            ),
            "app/array/ops.py": (
                "import numpy as np\n"
                "from app.kernel.pure_types import PureId\n\n"
                "class ArrayOp:\n"
                "    def owner(self) -> PureId:\n"
                "        _ = np\n"
                "        return PureId()\n"
            ),
        },
    )

    idx = RepositoryQueryIndex.load(tmp_path)
    sg = SymbolDependencyGraph.from_query_index(idx)
    stratum_graph = DeclaredRoot.stratum_graph_for(tmp_path / "app/kernel/pure_types.py")

    bridge = sg.module_bridge_summary(
        "app.kernel.mixed_config",
        is_upper_symbol=lambda s: s.startswith("app.array."),
        is_upper_module=lambda m: m == "app.array" or m.startswith("app.array."),
        forbid_externals=frozenset({"numpy"}),
    )
    assert bridge.bridge_symbols == ("app.kernel.mixed_config.ArrayBridgeConfig",)
    assert len(bridge.clean_symbols) == 3

    bounds = sg.evaluate_strata(stratum_graph)
    b_seam = bounds["app.kernel.seam_mod.bottleneck"]
    assert b_seam.is_inverted is True
    assert b_seam.min_legal_strata == ("L3_array",)
    assert b_seam.max_caller_strata == ("L1_kernel",)

    b_bridge = bounds["app.kernel.mixed_config.ArrayBridgeConfig"]
    assert b_bridge.is_inverted is False
    assert b_bridge.is_misplaced is True
    assert b_bridge.feasible_strata == ("L3_array",)

    rc = _FastSubcommand.__registry__["boundary"].run(
        [
            "--lower",
            "L1_kernel",
            "--upper",
            "L3_array",
            "--json",
            str(tmp_path),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    plan = payload["plans"][0]
    pure_mods = {m["module"] for m in plan["pure_hoists"]}
    mixed_mods = {m["module"] for m in plan["mixed_file_splits"]}
    seam_syms = {s["symbol"] for s in plan["inversion_seams"]}

    assert "app.array.pure_helper" in pure_mods
    assert "app.kernel.mixed_config" in mixed_mods
    assert len(seam_syms) == 1


def test_stratum_detector_blocks_type_checking_and_local_escape_hatches(
    tmp_path: Path,
) -> None:
    _write_files(
        tmp_path,
        {
            "pyproject.toml": (
                '[project]\nname = "escape"\n\n'
                "[tool.nominal-refactor-advisor.strata.L1_core]\n"
                'modules = ["escape.core"]\n'
                "allows = []\n"
                'forbid-external = ["numpy"]\n\n'
                "[tool.nominal-refactor-advisor.strata.L3_array]\n"
                'modules = ["escape.array"]\n'
                'allows = ["L1_core"]\n'
            ),
            "escape/__init__.py": "",
            "escape/core/__init__.py": "",
            "escape/array/__init__.py": "",
            "escape/array/engine.py": "class ArrayEngine:\n    pass\n",
            "escape/core/sneaky.py": (
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n"
                "    from escape.array.engine import ArrayEngine\n\n"
                "def run_lazy() -> None:\n"
                "    import numpy\n"
                "    _ = numpy\n"
            ),
        },
    )
    mods = []
    for p in sorted(tmp_path.rglob("*.py")):
        rel = p.relative_to(tmp_path).with_suffix("")
        parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
        src = p.read_text()
        mods.append(ParsedModule(p, ".".join(parts), ast.parse(src), src))
    parsed = ParsedModuleSet(tuple(mods))
    detector = StratumBoundaryViolationDetector()
    findings = detector.detect(parsed, DetectorConfig())
    summaries = [f.summary for f in findings]

    assert any("TYPE_CHECKING import" in s and "escape.array.engine" in s for s in summaries)
    assert any("local import inside `run_lazy`" in s and "numpy" in s for s in summaries)
    assert any("nra boundary --lower L1_core --upper L3_array" in s for s in summaries)


def test_diff_base_blocks_concrete_to_object_any_widening(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "pyproject.toml": '[project]\nname = "widen"\n',
            "widen/__init__.py": "",
            "widen/types.py": "class ArrayBridge:\n    pass\n",
            "widen/service.py": (
                "from widen.types import ArrayBridge\n\n"
                "class Runner:\n"
                "    bridge: ArrayBridge\n"
                "    def run(self, x: ArrayBridge) -> ArrayBridge:\n"
                "        return x\n"
            ),
        },
    )
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=tmp_path, check=True)

    (tmp_path / "widen/service.py").write_text(
        "from typing import Any\n\n"
        "class Runner:\n"
        "    bridge: object\n"
        "    def run(self, x: Any) -> object | None:\n"
        "        return x\n"
    )

    report = run_diff_base_analysis(
        (tmp_path,),
        base_ref="HEAD",
        config=DetectorConfig(),
        source_policy=PythonSourcePathPolicy(),
        cache_dir=None,
        use_parse_cache=False,
        analysis_workers=1,
        auto_context_root=False,
    )
    widening = [
        f
        for f in report.new_findings
        if f.detector_id == "type_annotation_widening_escape"
    ]
    assert len(widening) == 3
    joined = "\n".join(f.summary for f in widening)
    assert "`ArrayBridge` -> `object`" in joined
    assert "`ArrayBridge` -> `Any`" in joined
    assert "`ArrayBridge` -> `object | None`" in joined


def test_boundary_surfaces_1_command_split_recipes_and_stop_flags(tmp_path: Path) -> None:
    import argparse
    from nominal_refactor_advisor.query_index import RepositoryQueryIndex
    from nominal_refactor_advisor.query_verbs.boundary import BoundaryQueryVerb

    _write_files(
        tmp_path,
        {
            "pyproject.toml": '[project]\nname = "demo"\n',
            "demo/__init__.py": "",
            "demo/lower/__init__.py": "",
            "demo/upper/__init__.py": "",
            "demo/upper/api.py": "def heavy() -> int:\n    return 99\n",
            "demo/lower/mixed.py": (
                "from demo.upper.api import heavy\n\n"
                "def pure_helper(x: int) -> int:\n"
                "    return x + 1\n\n"
                "def upper_bridge() -> int:\n"
                "    return heavy()\n"
            ),
        },
    )
    index = RepositoryQueryIndex.load(tmp_path)
    parser = argparse.ArgumentParser()
    BoundaryQueryVerb.configure_parser(parser)

    # Text output surfaces per-file codemod command and 1-command bulk runner
    args = parser.parse_args(
        ["--lower", "demo.lower", "--upper", "demo.upper", "--dest-dir", "demo/lower"]
    )
    res = BoundaryQueryVerb.execute(index, args)
    rendered = res.text
    assert "cmd: nra codemod extract demo/lower/mixed.py demo/lower/mixed_extracted.py" in rendered
    assert "--roots pure_helper" in rendered
    assert "--stop upper_bridge" in rendered
    assert "-> 1-command split: nra boundary" in rendered
    assert "--execute-plan [--apply] [--drop-failing]" in rendered

    # --emit-plan includes --stop for bridge symbols
    plan_args = parser.parse_args(
        [
            "--lower", "demo.lower",
            "--upper", "demo.upper",
            "--dest-dir", "demo/lower",
            "--emit-plan",
        ]
    )
    plan_res = BoundaryQueryVerb.execute(index, plan_args)
    steps = plan_res.json_payload["steps"]
    assert len(steps) == 2
    assert steps[0][0] == "move"
    assert steps[1][0] == "extract"
    assert "--roots" in steps[1]
    assert "--stop" in steps[1]
    assert "upper_bridge" in steps[1]


def test_boundary_execute_plan_dry_run_and_apply_splits_mixed_file(tmp_path: Path) -> None:
    import argparse
    from nominal_refactor_advisor.query_index import RepositoryQueryIndex
    from nominal_refactor_advisor.query_verbs.boundary import BoundaryQueryVerb

    _write_files(
        tmp_path,
        {
            "pyproject.toml": '[project]\nname = "demo"\n',
            "demo/__init__.py": "",
            "demo/lower/__init__.py": "",
            "demo/upper/__init__.py": "",
            "demo/upper/api.py": "def heavy() -> int:\n    return 99\n",
            "demo/lower/mixed.py": (
                "from demo.upper.api import heavy\n\n"
                "def pure_helper(x: int) -> int:\n"
                "    return x + 1\n\n"
                "def upper_bridge() -> int:\n"
                "    return heavy()\n"
            ),
            "demo/caller.py": (
                "from demo.lower.mixed import pure_helper\n\n"
                "VAL = pure_helper(41)\n"
            ),
        },
    )
    index = RepositoryQueryIndex.load(tmp_path)
    parser = argparse.ArgumentParser()
    BoundaryQueryVerb.configure_parser(parser)
    extracted = tmp_path / "demo/lower/mixed_extracted.py"

    # Dry-run preview does not write to disk
    dry_args = parser.parse_args(
        [
            "--lower", "demo.lower",
            "--upper", "demo.upper",
            "--dest-dir", "demo/lower",
            "--execute-plan",
        ]
    )
    dry_res = BoundaryQueryVerb.execute(index, dry_args)
    assert dry_res.json_payload["applied"] is False
    assert len(dry_res.json_payload["executed_steps"]) == 2
    assert any(p.endswith("mixed_extracted.py") for p in dry_res.json_payload["created_files"])
    assert not extracted.exists()

    # --apply splits the file and rewrites caller imports
    apply_args = parser.parse_args(
        [
            "--lower", "demo.lower",
            "--upper", "demo.upper",
            "--dest-dir", "demo/lower",
            "--apply",
        ]
    )
    apply_res = BoundaryQueryVerb.execute(index, apply_args)
    assert apply_res.json_payload["applied"] is True
    assert extracted.exists()
    extracted_src = extracted.read_text(encoding="utf-8")
    assert "def pure_helper" in extracted_src
    assert "upper_bridge" not in extracted_src
    assert "demo.lower.mixed_extracted" in (tmp_path / "demo/caller.py").read_text(encoding="utf-8")


def test_execute_boundary_plan_steps_drop_failing_skips_bad_step(tmp_path: Path) -> None:
    from nominal_refactor_advisor.query_verbs.boundary import execute_boundary_plan_steps

    _write_files(
        tmp_path,
        {
            "pyproject.toml": '[project]\nname = "demo"\n',
            "demo/__init__.py": "",
            "demo/lower/__init__.py": "",
            "demo/upper/__init__.py": "",
            "demo/upper/api.py": "def heavy() -> int:\n    return 99\n",
            "demo/lower/mixed.py": (
                "from demo.upper.api import heavy\n\n"
                "def pure_helper(x: int) -> int:\n"
                "    return x + 1\n\n"
                "def upper_bridge() -> int:\n"
                "    return heavy()\n"
            ),
        },
    )
    src = tmp_path / "demo/lower/mixed.py"
    dst = tmp_path / "demo/lower/mixed_extracted.py"
    steps = [
        ["extract", str(src), str(dst), "--roots", "pure_helper", "--stop", "upper_bridge"],
        ["extract", str(tmp_path / "demo/missing.py"), str(tmp_path / "demo/out.py"), "--roots", "nope"],
    ]
    outcome = execute_boundary_plan_steps(
        steps,
        root=tmp_path,
        apply=True,
        drop_failing=True,
    )
    assert outcome.applied is True
    assert len(outcome.executed_steps) == 1
    assert len(outcome.dropped_steps) == 1
    assert dst.exists()
