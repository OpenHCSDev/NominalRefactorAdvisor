"""End-to-end tests for `--emit-plan` on `nra query boundary` and `nra query slice` piped into `nra codemod chain`."""

from __future__ import annotations
import ast

import argparse
import json
from pathlib import Path

from nominal_refactor_advisor.codemod_cli import (
    ChainCodemodVerb,
    CodemodInvocation,
    _build_codemod_parser,
    _execute_codemod_argv,
)
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.boundary import BoundaryQueryVerb
from nominal_refactor_advisor.query_verbs.slice import SliceQueryVerb


def _run_chain(argv: list[str]) -> int:
    parser = _build_codemod_parser()
    args = parser.parse_args(argv)
    inv = CodemodInvocation(args=args, verb_cls=ChainCodemodVerb, argv=tuple(argv))
    fn = getattr(_execute_codemod_argv, "__wrapped__", _execute_codemod_argv)
    return int(fn(inv))


def test_boundary_emit_plan_executes_pure_hoist_and_mixed_split_via_chain(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "lower").mkdir()
    (root / "pkg" / "lower" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "upper").mkdir()
    (root / "pkg" / "upper" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "upper" / "ui.py").write_text(
        "class Widget:\n    pass\n",
        encoding="utf-8",
    )
    # Pure hoist: lives in upper, has zero upper deps
    (root / "pkg" / "upper" / "pure_math.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    # Mixed file: has both a clean function and a UI-dependent function
    (root / "pkg" / "upper" / "mixed.py").write_text(
        "from pkg.upper.ui import Widget\n\n"
        "def clean_helper(x: int) -> int:\n"
        "    return x * 2\n\n"
        "def make_widget() -> Widget:\n"
        "    return Widget()\n",
        encoding="utf-8",
    )
    (root / "pkg" / "lower" / "consumer.py").write_text(
        "from pkg.upper.pure_math import add\n"
        "from pkg.upper.mixed import clean_helper\n\n"
        "def total(x: int) -> int:\n"
        "    return add(clean_helper(x), 1)\n",
        encoding="utf-8",
    )

    index = RepositoryQueryIndex.load(root, use_cache=False)
    parser = argparse.ArgumentParser()
    BoundaryQueryVerb.configure_example_parser(parser)
    args = parser.parse_args(
        [
            "--lower",
            "pkg.lower",
            "--upper",
            "pkg.upper",
            "--emit-plan",
            "--dest-dir",
            str(root / "pkg" / "lower"),
        ]
    )
    res = BoundaryQueryVerb.execute(index, args)
    plan = ast.literal_eval(res.text)
    assert "steps" in plan and len(plan["steps"]) >= 1
    plan_file = tmp_path / "boundary_plan.json"
    plan_file.write_text(repr(plan), encoding="utf-8")

    code = _run_chain(
        ["chain", "--root", str(root), "--plan", str(plan_file), "--apply"]
    )
    assert code == 0
    assert (root / "pkg" / "lower" / "pure_math.py").exists()
    assert not (root / "pkg" / "upper" / "pure_math.py").exists()
    assert "from pkg.lower.pure_math import add" in (
        root / "pkg" / "lower" / "consumer.py"
    ).read_text(encoding="utf-8")


def test_slice_emit_plan_extracts_leaf_scc_via_chain(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "monolith.py").write_text(
        "def leaf_compute(x: int) -> int:\n"
        "    a = x + 1\n"
        "    b = a * 2\n"
        "    return b\n\n"
        "def orchestrate(x: int) -> int:\n"
        "    return leaf_compute(x) + 10\n",
        encoding="utf-8",
    )
    (root / "pkg" / "caller.py").write_text(
        "from pkg.monolith import leaf_compute\n\n"
        "def run() -> int:\n"
        "    return leaf_compute(3)\n",
        encoding="utf-8",
    )

    index = RepositoryQueryIndex.load(root, use_cache=False)
    parser = argparse.ArgumentParser()
    SliceQueryVerb.configure_verb_arguments(parser)
    args = parser.parse_args(["--min-lines", "2", "--emit-plan"])
    res = SliceQueryVerb.execute_one(index, "pkg.monolith", args)
    plan = ast.literal_eval(res.text)
    assert len(plan["steps"]) == 1
    assert plan["steps"][0][0] == "extract"
    plan_file = tmp_path / "slice_plan.json"
    plan_file.write_text(repr(plan), encoding="utf-8")

    code = _run_chain(
        ["chain", "--root", str(root), "--plan", str(plan_file), "--apply"]
    )
    assert code == 0
    dest_file = Path(plan["steps"][0][2])
    assert dest_file.exists()
    assert "def leaf_compute" in dest_file.read_text(encoding="utf-8")
    assert "def leaf_compute" not in (root / "pkg" / "monolith.py").read_text(
        encoding="utf-8"
    )
    assert dest_file.stem in (root / "pkg" / "caller.py").read_text(encoding="utf-8")


def test_execute_query_suppresses_read_footer_for_emit_plan(
    tmp_path: Path,
    capsys: object,
) -> None:
    from nominal_refactor_advisor.query import run_query_argv

    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "mono.py").write_text(
        "def helper(x: int) -> int:\n    return x + 1\n\n"
        "def cluster_fn(x: int) -> int:\n"
        "    a = helper(x)\n"
        "    b = a * 2\n"
        "    c = b + 3\n"
        "    return c\n",
        encoding="utf-8",
    )
    code = run_query_argv(
        ["slice", "pkg.mono", "--root", str(root), "--no-cache", "--min-lines", "4", "--emit-plan"]
    )
    assert code == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "READ:" not in captured.out
    plan = ast.literal_eval(captured.out)
    assert len(plan["steps"]) == 1
    assert plan["steps"][0][0] == "extract"
    assert "cluster_fn" in plan["steps"][0][4]
