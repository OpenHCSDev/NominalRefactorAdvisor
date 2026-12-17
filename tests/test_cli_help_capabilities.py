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


def test_help_leads_with_high_leverage_workflows_without_hedging() -> None:
    top = _run_help("--help")
    assert "nra query leverage . --emit-chain" in top
    assert "nra query parallel-paths . --emit-chain" in top
    assert "nra fix --frontier --apply --drop-failing" in top
    assert "nra codemod chain" in top
    assert "collapse-hollow-subclasses" in top
    assert "collapse-hollow-to-enum" in top
    assert "push-enum-switch" in top
    assert "collapse-converter-chain" in top
    assert "delete-member" in top
    assert "HEAVY MERGE GATE" not in top
    assert "non-actionable" not in top
    assert "--codemod-source-index" not in top

    codemod = _run_help("codemod", "--help")
    assert "nra codemod chain" in codemod
    assert "collapse-converter-chain" in codemod
    assert "collapse-hollow-to-enum" in codemod
    assert "push-enum-switch" in codemod
    assert "delete-member" in codemod
    assert "not proof of complete" not in codemod
    assert "from nominal_refactor_advisor.codemod import" not in codemod

    query = _run_help("query", "--help")
    assert "nra query parallel-paths . --emit-chain" in query
    assert "unproved" not in query
