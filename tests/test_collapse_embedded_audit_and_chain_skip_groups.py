from __future__ import annotations

import tempfile
from pathlib import Path

from nominal_refactor_advisor.analysis_scope import AnalysisPathScope
from nominal_refactor_advisor.codemod_cli import (
    SkippedCodemodGroup,
    SkippedCodemodStep,
    snapshot_from_paths,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.member_delete import DeleteClassMemberOperation


def test_snapshot_includes_sibling_tests_for_src_root() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "pyproject.toml").write_text(
            '[project]\nname = "demo"\n[tool.setuptools.packages.find]\nwhere = ["src"]\nexclude = ["tests*"]\n',
            encoding="utf-8",
        )
        (root / "src" / "pkg").mkdir(parents=True)
        (root / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (root / "src" / "pkg" / "model.py").write_text(
            "class Model:\n    legacy: int = 1\n",
            encoding="utf-8",
        )
        (root / "tests").mkdir()
        (root / "tests" / "test_model.py").write_text(
            "from pkg.model import Model\n\ndef test_reads():\n    assert Model.legacy == 1\n",
            encoding="utf-8",
        )

        scope_no_tests = AnalysisPathScope.from_requested_roots(
            (root / "src",), auto_context=True, include_tests=False
        )
        assert root / "tests" not in scope_no_tests.analysis_roots

        scope_with_tests = AnalysisPathScope.from_requested_roots(
            (root / "src",), auto_context=True, include_tests=True
        )
        assert root / "tests" in scope_with_tests.analysis_roots

        snap = snapshot_from_paths((root / "src",), include_tests=True)
        paths = {Path(p.file_path).name for p in snap.parsed_modules}
        assert "test_model.py" in paths

        op = DeleteClassMemberOperation(
            target=SourceRewriteTarget(file_path=str(root / "src" / "pkg" / "model.py"), qualname="Model"),
            member_name="legacy",
        )
        try:
            op.source_edits_from_snapshot(snap)
        except NeedsInput as exc:
            assert "test_model.py" in str(exc), f"unexpected exc: {exc}"
        else:
            raise AssertionError("Expected DeleteClassMemberOperation to block on test_model.py read")


def test_delete_member_flags_embedded_python_code_strings() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
        (root / "src" / "pkg").mkdir(parents=True)
        (root / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (root / "src" / "pkg" / "exports.py").write_text(
            "class Exports:\n    legacy_flag: bool = True\n",
            encoding="utf-8",
        )
        (root / "tests").mkdir()
        (root / "tests" / "test_subprocess.py").write_text(
            'import subprocess\n\ndef test_cli():\n    code = """\nfrom pkg.exports import Exports\nassert Exports.legacy_flag is True\n"""\n    subprocess.run(["python", "-c", code])\n',
            encoding="utf-8",
        )

        snap = snapshot_from_paths((root / "src",), include_tests=True)
        op = DeleteClassMemberOperation(
            target=SourceRewriteTarget(file_path=str(root / "src" / "pkg" / "exports.py"), qualname="Exports"),
            member_name="legacy_flag",
        )
        try:
            op.source_edits_from_snapshot(snap)
        except NeedsInput as exc:
            assert "test_subprocess.py" in str(exc), f"unexpected exc: {exc}"
            assert "embedded Python string" in str(exc), f"unexpected exc: {exc}"
        else:
            raise AssertionError("Expected DeleteClassMemberOperation to block on embedded Python string")


def test_skip_groups_separate_nra_backlog_from_source_overhaul() -> None:
    steps = (
        SkippedCodemodStep(
            step_index=0,
            verb_name="inline-forwarder",
            error_type="NeedsInput",
            error="missing proof 1",
            needed_inputs=(NeededInput.PROOF,),
        ),
        SkippedCodemodStep(
            step_index=2,
            verb_name="inline-forwarder",
            error_type="NeedsInput",
            error="missing proof 2",
            needed_inputs=(NeededInput.PROOF,),
        ),
        SkippedCodemodStep(
            step_index=1,
            verb_name="delete-member",
            error_type="NeedsInput",
            error="live caller remains",
            needed_inputs=(NeededInput.SOURCE_CHANGE,),
        ),
    )
    groups = SkippedCodemodGroup.group_steps(steps)
    assert len(groups) == 2
    assert groups[0].bucket == "nra_backlog"
    assert groups[0].needed_input_values == ("proof",)
    assert groups[0].step_count == 2
    assert groups[0].step_indices == (0, 2)
    assert groups[1].bucket == "source_overhaul"
    assert groups[1].needed_input_values == ("source_change",)
    assert groups[1].step_count == 1
    assert groups[1].step_indices == (1,)


if __name__ == "__main__":
    test_snapshot_includes_sibling_tests_for_src_root()
    test_delete_member_flags_embedded_python_code_strings()
    test_skip_groups_separate_nra_backlog_from_source_overhaul()
    print("ALL 3 TESTS PASSED")
