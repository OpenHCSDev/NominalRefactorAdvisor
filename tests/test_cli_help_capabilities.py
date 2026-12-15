from __future__ import annotations

import subprocess
import sys


def _run_help(*args: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-m", "nominal_refactor_advisor", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return " ".join(proc.stdout.split())


def test_top_level_help_surfaces_unification_and_gates() -> None:
    out = _run_help("--help")
    assert "parallel-paths" in out
    assert "Compression (-LOC)" in out
    assert "generalization_tax" in out
    assert "combined prod net-LOC" in out
    assert "--with SIBLING" in out


def test_query_subcommand_help_surfaces_cross_repo_and_hole_diffs() -> None:
    pp = _run_help("query", "parallel-paths", "--help")
    assert "hole diffs" in pp
    assert "converter-chain" in pp
    assert "unification clustering" in pp

    sm = _run_help("query", "shared-members", "--help")
    assert "--with cross-repo" in sm
    assert "unification clustering" in sm
