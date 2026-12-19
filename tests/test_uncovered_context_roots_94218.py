from __future__ import annotations


from pathlib import Path
from typing import Any, cast

from nominal_refactor_advisor.analysis_scope import AnalysisContextRootResolver, AnalysisPathScope
from nominal_refactor_advisor.diff_base import (
    DiffBaseReport,
    UncoveredContextRootDetail,
    UnverifiedZeroCallerCandidate,
)


def _make_src_layout_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname = 'demo'\n", encoding="utf-8")
    for rel in (
        "src/agent_comms/__init__.py",
        "src/agent_comms/execution.py",
        "src/agent_comms_hooks/__init__.py",
        "src/agent_comms_hooks/hook.py",
        "scripts/run.py",
        "tools/check.py",
    ):
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("VALUE = 1\n", encoding="utf-8")
    return repo


def test_src_layout_container_expands_to_packages_not_bare_src(tmp_path: Path) -> None:
    repo = _make_src_layout_repo(tmp_path)
    roots = (
        repo / "src" / "agent_comms",
        repo / "src" / "agent_comms_hooks",
        repo / "scripts",
        repo / "tools",
    )
    resolved = AnalysisContextRootResolver(roots).context_roots()
    assert (repo / "src") not in resolved
    scope = AnalysisPathScope(analysis_roots=roots, report_roots=())
    assert scope.uncovered_context_roots() == ()
    assert scope.uncovered_context_root_details() == ()


def test_uncovered_sibling_under_src_names_exact_package_and_trigger(tmp_path: Path) -> None:
    repo = _make_src_layout_repo(tmp_path)
    scope = AnalysisPathScope(
        analysis_roots=(repo / "src" / "agent_comms", repo / "scripts", repo / "tools"),
        report_roots=(repo / "src" / "agent_comms" / "execution.py",),
    )
    details = scope.uncovered_context_root_details()
    assert [d.root for d in details] == [repo / "src" / "agent_comms_hooks"]
    detail = details[0]
    assert detail.relation == "sibling_package"
    assert (repo / "src" / "agent_comms") in detail.triggered_by


def test_uncovered_enclosing_package_detail_and_markdown_rendering(tmp_path: Path) -> None:
    repo = _make_src_layout_repo(tmp_path)
    file_target = repo / "src" / "agent_comms" / "execution.py"
    scope = AnalysisPathScope(analysis_roots=(file_target,), report_roots=(file_target,))
    details = scope.uncovered_context_root_details()
    by_root = {d.root: d for d in details}
    assert (repo / "src") not in by_root
    enclosing = by_root[repo / "src" / "agent_comms"]
    assert enclosing.relation == "enclosing_package"
    assert enclosing.triggered_by == (file_target,)
    assert by_root[repo / "src" / "agent_comms_hooks"].relation == "sibling_package"

    report = DiffBaseReport(
        base_ref="origin/main",
        base_commit="0" * 40,
        repo_root=str(repo),
        changed_files=("src/agent_comms/execution.py",),
        new_findings=(),
        gone_findings=(),
        unchanged_count=0,
        head_finding_count=0,
        base_finding_count=0,
        head_seconds=0.0,
        base_seconds=0.0,
        total_seconds=0.0,
        inputs=cast(Any, None),
        unverified_zero_caller_candidates=(
            UnverifiedZeroCallerCandidate(
                location="src/agent_comms/execution.py:10",
                symbol="Runner.launch",
                scanned_module_count=1,
            ),
        ),
        uncovered_context_roots=("src/agent_comms", "src/agent_comms_hooks"),
        uncovered_context_root_details=(
            UncoveredContextRootDetail(
                root="src/agent_comms",
                relation="enclosing_package",
                triggered_by=("src/agent_comms/execution.py",),
                suggested_with="--with src/agent_comms",
                reason="enclosing package of src/agent_comms/execution.py; pass `--with src/agent_comms`",
            ),
            UncoveredContextRootDetail(
                root="src/agent_comms_hooks",
                relation="sibling_package",
                triggered_by=("src/agent_comms/execution.py",),
                suggested_with="--with src/agent_comms_hooks",
                reason="sibling package of src/agent_comms/execution.py; pass `--with src/agent_comms_hooks`",
            ),
        ),
    )
    md = report.format_markdown()
    assert "--with src/agent_comms --with src/agent_comms_hooks" in md
    assert "enclosing package of src/agent_comms/execution.py" in md
    payload = cast(dict[str, Any], DiffBaseReport.project_json_object(report))
    assert payload["uncovered_context_roots"] == ("src/agent_comms", "src/agent_comms_hooks")
    assert payload["uncovered_context_root_details"][0]["suggested_with"] == "--with src/agent_comms"
