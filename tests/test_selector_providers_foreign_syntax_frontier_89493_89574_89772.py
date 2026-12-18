from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from nominal_refactor_advisor.codemod_selection_context import AstTargetNodeKind
from nominal_refactor_advisor.codemod_selection_context import (
    CodemodSelectorContext,
    ResolvedClassTarget,
)
from nominal_refactor_advisor.query import run_query_argv
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.refactor_frontier import (
    HorizontalUnificationCandidate,
    RefactorPlanFrontier,
)


def test_required_symbol_distinguishes_competing_provider_roots_from_absent_89493() -> None:
    target = ResolvedClassTarget(
        target_id="t1",
        file_id="f1",
        file_path="/sdk/arraypipe/source.py",
        node_kind=AstTargetNodeKind.CLASS,
        name="SourceBindingsDeclaration",
        qualname="SourceBindingsDeclaration",
        line=49,
        end_line=60,
        node=ast.ClassDef(name="SourceBindingsDeclaration", bases=[], keywords=[], body=[], decorator_list=[]),
    )

    class _ShadowedContext:
        def class_symbol_for(self, *, file_path: str, qualname: str) -> str | None:
            return None

        def competing_class_files_for(self, *, file_path: str, qualname: str) -> tuple[str, ...]:
            return ("/ohs/external/arraypipe/source.py",)

    with pytest.raises(ValueError) as exc_info:
        target.required_symbol(cast(CodemodSelectorContext, _ShadowedContext()))
    msg = str(exc_info.value)
    assert "competing physical provider root(s)" in msg
    assert "/ohs/external/arraypipe/source.py" in msg
    assert "exclude_paths" in msg

    class _AbsentContext:
        def class_symbol_for(self, *, file_path: str, qualname: str) -> str | None:
            return None

        def competing_class_files_for(self, *, file_path: str, qualname: str) -> tuple[str, ...]:
            return ()

    with pytest.raises(ValueError, match="absent from the family index"):
        target.required_symbol(cast(CodemodSelectorContext, _AbsentContext()))


def test_query_skips_foreign_python2_syntax_in_workspace_and_reports_notice_89574(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    owned = tmp_path / "blind_intensity_analysis.py"
    owned.write_text("def analyze(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    vendor_dir = tmp_path / "xdg" / "cache" / "Fiji" / "plugins"
    vendor_dir.mkdir(parents=True)
    jython = vendor_dir / "Cover_Maker.py"
    jython.write_text("def run(dbpath):\n    print dbpath\n", encoding="utf-8")

    index = RepositoryQueryIndex.load(tmp_path, use_cache=False)
    assert any(m.source_path == str(owned.resolve()) for m in index.modules)
    assert len(index.skipped_foreign_syntax) == 1
    assert "Cover_Maker.py" in index.skipped_foreign_syntax[0].format_notice()

    rc = run_query_argv(["symbol", "analyze", str(tmp_path), "--no-cache"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "analyze" in captured.out
    assert "Cover_Maker.py" in captured.err
    assert "--root" in captured.err

    with pytest.raises(SystemExit) as single_exc:
        run_query_argv(["symbol", "run", str(jython), "--no-cache"])
    assert single_exc.value.code == 2
    single_err = capsys.readouterr().err
    assert "Cover_Maker.py" in single_err
    assert "--root" in single_err


def test_frontier_redesign_guidance_distinguishes_wiring_preservation_89772() -> None:
    frontier = RefactorPlanFrontier(
        slices=(),
        total_certified_savings=0,
        frontier_savings=0,
        unification_candidates=(
            HorizontalUnificationCandidate(
                kind="dto_overlap",
                title="ValTelemetry family",
                estimated_removable_loc=120,
                member_count=6,
                command="nra query state-shapes --in telemetry.py",
                detail="6 overlapping shapes",
            ),
            HorizontalUnificationCandidate(
                kind="hollow_subclass",
                title="SmallLeaf",
                estimated_removable_loc=12,
                member_count=2,
                command="nra codemod collapse-hollow-subclasses a.py",
                detail="2 hollow leaves",
            ),
        ),
    )
    guidance = frontier.redesign_guidance
    assert len(guidance) == 2
    assert any("preserve today's wiring" in g and "required" in g for g in guidance)
    assert any("ownership/data-flow redesign" in g for g in guidance)
    md = "\n".join(frontier.markdown_summary_lines())
    assert "Guidance:" in md
    assert "ownership/data-flow redesign" in md
