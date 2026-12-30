"""Regression test for MissingRecipeEvaluatorEvaluation dataclass field initialization."""

from __future__ import annotations

import tempfile
import textwrap
from pathlib import Path

from nominal_refactor_advisor.analysis import (
    DetectorConfig,
    analyze_detector_types,
    parse_python_module_roots,
)
from nominal_refactor_advisor.codemod_runtime import (
    FindingRecipeSynthesisAttempt,
    FindingRecipeSynthesisStatus,
    MissingRecipeEvaluatorEvaluation,
)
from nominal_refactor_advisor.detectors._mode_bag_and_sibling_predicate import (
    ManufacturedAbsenceDetector,
)


def test_missing_recipe_evaluator_evaluation_preserves_no_evaluator_status() -> None:
    with tempfile.TemporaryDirectory(prefix="nra_no_eval_") as raw_dir:
        root = Path(raw_dir)
        src_file = root / "pkg" / "sample.py"
        src_file.parent.mkdir(parents=True, exist_ok=True)
        (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        src_file.write_text(
            textwrap.dedent(
                """\
                from __future__ import annotations

                def lookup_or_zero(items: dict[str, int], key: str) -> int:
                    found = items.get(key)
                    if found is None:
                        return 0
                    return found
                """
            ),
            encoding="utf-8",
        )
        parsed = parse_python_module_roots((root,))
        findings = analyze_detector_types(
            parsed,
            DetectorConfig(),
            detector_types=(ManufacturedAbsenceDetector,),
        )
        assert findings, "Expected ManufacturedAbsenceDetector finding"

        record = FindingRecipeSynthesisAttempt(
            finding=findings[0],
            selector_context=None,
        ).evaluate()
        assert record.evaluation == MissingRecipeEvaluatorEvaluation()
        assert record.status == FindingRecipeSynthesisStatus.NO_EVALUATOR
        assert record.evaluation.rejection_reason == FindingRecipeSynthesisStatus.NO_EVALUATOR.default_reason
        assert record.evaluation.needs == FindingRecipeSynthesisStatus.NO_EVALUATOR.default_needs
        assert "INTERNAL SYNTHESIS ERROR" not in record.evaluation.rejection_reason


def test_descriptor_and_field_recipe_evaluation_subclasses_expose_rejection_reason() -> None:
    from nominal_refactor_advisor.codemod_preflight import (
        CodemodOperationPreflightReport,
        CodemodPlanPreflightReport,
        CodemodPreflightStatus,
    )
    from nominal_refactor_advisor.codemod_runtime import (
        CoveredRecipeEvaluation,
        ExecutableRecipeEvaluation,
        FindingRecipeSynthesisStatus,
        IneffectiveRecipeEvaluation,
        MissingActionKeysRecipeEvaluation,
        MissingRecipeEvaluatorEvaluation,
        RefactorRecipe,
        RejectedRecipeEvaluation,
        RejectedRecipeProposalEvaluation,
        UnprovedRecipePlanEvaluation,
    )
    from nominal_refactor_advisor.needed_input import NeededInput

    recipe = object.__new__(RefactorRecipe)
    preflight = CodemodPlanPreflightReport(
        (
            CodemodOperationPreflightReport(
                operation="op",
                status=CodemodPreflightStatus.FAILED,
                message="preflight blocked",
                detail=None,
                needs=(NeededInput.OPERATION,),
            ),
        )
    )

    missing = MissingRecipeEvaluatorEvaluation()
    assert missing.rejection_reason == FindingRecipeSynthesisStatus.NO_EVALUATOR.default_reason

    rejected = RejectedRecipeEvaluation(evaluation_declaration_type=object, reason="safety check failed", needs=())
    assert rejected.rejection_reason == "safety check failed"

    covered = CoveredRecipeEvaluation(evaluation_declaration_type=object, rejection_reason="covered by primary")
    assert covered.rejection_reason == "covered by primary"

    rejected_proposal = RejectedRecipeProposalEvaluation(
        evaluation_declaration_type=object,
        proposed_recipe=recipe,
        preflight=preflight,
    )
    assert rejected_proposal.rejection_reason == "preflight blocked"

    executable = ExecutableRecipeEvaluation(executable_recipe=recipe, evaluation_declaration_type=object)
    assert executable.rejection_reason == ""

    unproved = UnprovedRecipePlanEvaluation(
        executable_recipe=recipe,
        evaluation_declaration_type=object,
        reason="pair incompatible",
    )
    assert unproved.rejection_reason == "pair incompatible"

    no_keys = MissingActionKeysRecipeEvaluation(executable_recipe=recipe, evaluation_declaration_type=object)
    assert no_keys.rejection_reason == ""

    ineffective = IneffectiveRecipeEvaluation(executable_recipe=recipe, evaluation_declaration_type=object)
    assert ineffective.rejection_reason == ""
