from __future__ import annotations

from nominal_refactor_advisor.detectors._slop_factories import (
    HorizontalSubclassExplosionDetector,
)
from nominal_refactor_advisor.diff_base import _diff_normalized_findings
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation


def _hollow_finding(
    file_path: str,
    base_name: str,
    leaf_names: tuple[str, ...],
) -> RefactorFinding:
    spec = HorizontalSubclassExplosionDetector.finding_spec
    return RefactorFinding(
        pattern_id=spec.pattern_id,
        title=spec.title,
        why=spec.why,
        capability_gap=spec.capability_gap,
        relation_context=spec.relation_context,
        capability_tags=spec.capability_tags,
        observation_tags=spec.observation_tags,
        detector_id=HorizontalSubclassExplosionDetector.detector_id,
        summary=f"Base class `{base_name}` has {len(leaf_names)} hollow subclasses.",
        evidence=(
            SourceLocation(file_path, 10, base_name),
            *(
                SourceLocation(file_path, 20 + i, leaf)
                for i, leaf in enumerate(leaf_names)
            ),
        ),
    )


def test_factoring_unchanged_leaves_into_new_parent_is_unchanged() -> None:
    fp = "train_offbox/specs/training_target.py"
    leaves = tuple(f"VimLeaf{i}" for i in range(10))
    base_findings = (
        _hollow_finding(fp, "VimLessonTarget", leaves),
        _hollow_finding(fp, "VimInteractiveLessonMember", leaves),
    )
    head_findings = (
        _hollow_finding(fp, "InteractiveVimLessonTarget", leaves),
    )

    new_f, _gone_f, unchanged_f = _diff_normalized_findings(
        head_findings, base_findings, changed_files=frozenset({fp})
    )
    assert len(new_f) == 0
    assert len(unchanged_f) == 1
    assert unchanged_f[0].evidence[0].symbol == "InteractiveVimLessonTarget"


def test_splitting_unchanged_leaves_from_surviving_parent_is_unchanged() -> None:
    fp = "train_offbox/specs/training_target.py"
    surviving = tuple(f"SurvivingLeaf{i}" for i in range(7))
    factored = tuple(f"ReasoningLeaf{i}" for i in range(8))
    base_findings = (_hollow_finding(fp, "TrainingTarget", surviving + factored),)
    head_findings = (
        _hollow_finding(fp, "TrainingTarget", surviving),
        _hollow_finding(fp, "FoundationReasoningTarget", factored),
    )

    new_f, gone_f, unchanged_f = _diff_normalized_findings(
        head_findings, base_findings, changed_files=frozenset({fp})
    )
    assert len(new_f) == 0
    assert len(gone_f) == 0
    assert len(unchanged_f) == 2


def test_adding_one_new_leaf_under_factored_parent_is_still_new() -> None:
    fp = "train_offbox/specs/training_target.py"
    existing = tuple(f"ReasoningLeaf{i}" for i in range(8))
    base_findings = (_hollow_finding(fp, "TrainingTarget", existing),)
    head_findings = (
        _hollow_finding(fp, "FoundationReasoningTarget", existing + ("BrandNewLeaf",)),
    )

    new_f, _gone_f, _unchanged_f = _diff_normalized_findings(
        head_findings, base_findings, changed_files=frozenset({fp})
    )
    assert len(new_f) == 1
    assert new_f[0].evidence[0].symbol == "FoundationReasoningTarget"


def test_brand_new_parent_with_brand_new_leaves_is_still_new() -> None:
    fp = "train_offbox/specs/training_target.py"
    head_findings = (
        _hollow_finding(fp, "FreshParent", tuple(f"FreshLeaf{i}" for i in range(6))),
    )

    new_f, _gone_f, _unchanged_f = _diff_normalized_findings(
        head_findings, (), changed_files=frozenset({fp})
    )
    assert len(new_f) == 1
