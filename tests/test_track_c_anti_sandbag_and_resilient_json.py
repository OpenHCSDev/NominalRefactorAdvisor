"""Tests for Track C: anti-sandbagging next-related-batch callout (80771) and resilient plan JSON (80776)."""

from __future__ import annotations

import ast
def _to_native_payload(obj):
    return obj.to_payload() if hasattr(obj, 'to_payload') else asdict(obj)


import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest

from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_payload import (
    CodemodPayloadRecord,
    DataclassPayloadProjection,
    PayloadRecordArrayValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_runtime import (
    CodemodPlanDocument,
    FindingRecipeFrontierBudget,
    FindingRecipePlan,
    FindingRecipeSynthesisReport,
    FindingRecipeTrajectoryFrontier,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.diff_base import (
    DiffBaseReport,
    RelatedUneditedBatchCallout,
    StructuralCouplingDelta,
    _build_next_related_unedited_batch,
)
from nominal_refactor_advisor.diff_report_inputs import DiffInputReceipt
from dataclasses import asdict
from nominal_refactor_advisor.models import (
    PatternId,
    RefactorFinding,
    SourceLocation,
)
from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.refactors.rebase_class import RebaseClassOperation


@dataclass(frozen=True)
class _SamplePayloadItem(CodemodPayloadRecord):
    label: str = codemod_payload_field(RequiredStringPayloadValueCodec())


@dataclass(frozen=True)
class _SamplePayloadContainer(DataclassPayloadProjection):
    items: tuple[_SamplePayloadItem, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(_SamplePayloadItem),
        default=(),
    )


def test_payload_binding_empty_string_error_names_owner_and_field() -> None:
    bad_container = _SamplePayloadContainer(
        items=(_SamplePayloadItem(label="ok"), _SamplePayloadItem(label="")),
    )
    with pytest.raises(ValueError) as exc_info:
        _to_native_payload(bad_container)
    msg = str(exc_info.value)
    assert "_SamplePayloadContainer.items" in msg
    assert "[1]" in msg
    assert "_SamplePayloadItem.label" in msg


def test_resilient_plan_json_preserves_valid_ops_and_reports_bad_step() -> None:
    good_op = RebaseClassOperation(
        target=SourceRewriteTarget.for_symbol("pkg/a.py", "ChildA"),
        old_base="OldBase",
        new_base="NewBase",
    )
    bad_op = RebaseClassOperation(
        target=SourceRewriteTarget.for_symbol("pkg/b.py", "ChildB"),
        old_base="",
        new_base="NewBase",
    )
    good_recipe = RefactorRecipe(
        recipe_id="recipe-good",
        reason="Rebase ChildA",
        operations=(good_op,),
    )
    bad_recipe = RefactorRecipe(
        recipe_id="recipe-bad",
        reason="Rebase ChildB",
        operations=(bad_op,),
    )
    plan = FindingRecipePlan(
        report=FindingRecipeSynthesisReport(records=()),
        document=CodemodPlanDocument(recipes=(good_recipe, bad_recipe)),
        trajectory_frontier=FindingRecipeTrajectoryFrontier(
            budget=FindingRecipeFrontierBudget(),
            branches=(),
            obstacles=(),
        ),
    )

    payload = plan.to_payload()
    dumped = repr(payload)
    parsed = ast.literal_eval(dumped)

    recipes = parsed["document"]["recipes"]
    assert len(recipes) == 1
    assert recipes[0]["recipe_id"] == "recipe-good"

    errors = parsed["serialization_errors"]
    assert len(errors) == 1
    assert errors[0]["recipe_id"] == "recipe-bad"
    assert errors[0]["step_index"] == 0
    assert errors[0]["operation_type"] == "RebaseClassOperation"
    assert "RebaseClassOperation.old_base" in errors[0]["error"]


def _make_finding(
    file_path: str,
    symbol: str,
    detector_id: str,
    *,
    line: int = 10,
) -> RefactorFinding:
    return RefactorFinding(
        pattern_id=PatternId.SHARED_ALGORITHM_AUTHORITY,
        title=f"Finding on {symbol}",
        why="Duplicated across sibling classes",
        capability_gap="Missing shared base",
        relation_context="same package",
        detector_id=detector_id,
        summary=f"Duplicate logic in {symbol}",
        evidence=(SourceLocation(file_path=file_path, line=line, symbol=symbol),),
    )


def test_next_related_unedited_batch_selects_largest_and_resolves_callers(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "edited.py").write_text("class Edited: pass\n")
    (pkg / "unedited_a.py").write_text("class Alpha: pass\n")
    (pkg / "unedited_b.py").write_text("class Beta: pass\n")
    (pkg / "caller_api.py").write_text(
        "from pkg.unedited_a import Alpha\n"
        "from pkg.unedited_b import Beta\n"
    )

    modules = parse_python_modules(tmp_path)
    import_graph = SourceModuleImportGraph.of_modules(modules)

    gone = (_make_finding("pkg/edited.py", "Edited", "duplicate_method_body"),)
    unchanged = (
        _make_finding("pkg/edited.py", "Edited", "duplicate_method_body"),
        _make_finding("pkg/unedited_a.py", "Alpha", "duplicate_method_body"),
        _make_finding("pkg/unedited_b.py", "Beta", "duplicate_method_body"),
        _make_finding("pkg/unedited_a.py", "Alpha", "other_small_detector"),
    )

    callout = _build_next_related_unedited_batch(
        unchanged_findings=unchanged,
        gone_findings=gone,
        changed_files=("pkg/edited.py",),
        touched_family_contexts=(),
        head_import_graph=import_graph,
        repo_root=tmp_path,
    )
    assert callout is not None
    assert callout.detector_id == "duplicate_method_body"
    assert callout.relation == "same detector as resolved finding"
    assert callout.finding_count == 2
    assert callout.file_paths == ("pkg/unedited_a.py", "pkg/unedited_b.py")
    assert "pkg/caller_api.py" in callout.caller_files
    assert callout.preview_command == (
        "nra fix pkg/unedited_a.py pkg/unedited_b.py --detector duplicate_method_body"
    )


def test_diff_base_markdown_renders_next_related_batch_right_beside_new_zero() -> None:
    callout = RelatedUneditedBatchCallout(
        relation="same detector as resolved finding",
        detector_id="duplicate_method_body",
        scope_label="pkg/sub",
        finding_count=5,
        estimated_loc=140,
        file_paths=("pkg/sub/a.py", "pkg/sub/b.py"),
        symbols=("Alpha", "Beta"),
        caller_files=("pkg/api.py",),
        preview_command="nra fix pkg/sub/a.py pkg/sub/b.py --detector duplicate_method_body",
    )
    report = DiffBaseReport(
        base_ref="origin/main",
        base_commit="1234567890abcdef",
        repo_root="/tmp/repo",
        changed_files=("pkg/sub/edited.py",),
        head_finding_count=5,
        base_finding_count=6,
        unchanged_count=5,
        new_findings=(),
        gone_findings=(),
        head_seconds=0.1,
        base_seconds=0.1,
        total_seconds=0.2,
        structural_delta=StructuralCouplingDelta(),
        inputs=cast(DiffInputReceipt, None),
        next_related_batch=callout,
    )
    md = report.format_markdown()
    lines = md.splitlines()
    new_line_idx = next(i for i, line in enumerate(lines) if "NEW: 0" in line)
    assert lines[new_line_idx + 1].startswith("NEXT RELATED BATCH OUTSIDE DIFF:")
    assert "`duplicate_method_body`" in lines[new_line_idx + 1]
    assert "~140 LOC" in lines[new_line_idx + 1]
    assert "callers (1): pkg/api.py" in md
    assert "preview: `nra fix pkg/sub/a.py pkg/sub/b.py --detector duplicate_method_body`" in md
