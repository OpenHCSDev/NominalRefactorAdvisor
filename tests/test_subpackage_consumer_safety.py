"""Regression tests for same-repo subpackage consumer safety in codemod preflight."""

from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod import run_codemod, snapshot_from_paths
from nominal_refactor_advisor.codemod_preflight import CodemodPlanPreflightError
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.class_base import DeleteUnusedBaseOperation
from nominal_refactor_advisor.refactors.collapse_mixin import (
    CollapseSingleConsumerMixinOperation,
)
from nominal_refactor_advisor.refactors.target_deletion import (
    DeleteUnusedDeclarationOperation,
)


def _write_tree(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _rewrite_target(file_path: Path, qualname: str) -> SourceRewriteTarget:
    return SourceRewriteTarget(file_path=str(file_path), qualname=qualname)


def _assert_rejected_on_subpackage(
    scan_root: Path,
    operation: DeleteUnusedBaseOperation
    | CollapseSingleConsumerMixinOperation
    | DeleteUnusedDeclarationOperation,
    *,
    excluded_consumer: Path,
    expected_symbol: str,
    expected_consumer_fragment: str,
) -> None:
    snapshot = snapshot_from_paths(scan_root, auto_context=False)
    covered = {Path(mod.file_path).resolve() for mod in snapshot.parsed_modules}
    assert excluded_consumer.resolve() not in covered

    with pytest.raises(CodemodPlanPreflightError) as exc_info:
        run_codemod(operation, snapshot=snapshot, apply=False)
    message = str(exc_info.value)
    assert expected_symbol in message
    assert expected_consumer_fragment in message


def test_delete_unused_base_rejects_uncovered_sibling_package_consumer(tmp_path: Path) -> None:
    _write_tree(
        tmp_path,
        {
            "pyproject.toml": '[project]\nname = "demo-repo"\nversion = "0.1.0"\n',
            "train_offbox/__init__.py": "",
            "train_offbox/specs/__init__.py": "",
            "train_offbox/specs/plain_metric.py": (
                "class PrimaryValCurveMetric:\n"
                "    pass\n\n"
                "class LossMetric(PrimaryValCurveMetric):\n"
                "    pass\n"
            ),
            "serving/__init__.py": "",
            "serving/gallery/__init__.py": "",
            "serving/gallery/curve_styles.py": (
                "from train_offbox.specs.plain_metric import PrimaryValCurveMetric\n\n"
                "STYLE_OWNER = PrimaryValCurveMetric\n"
            ),
        },
    )
    target_file = tmp_path / "train_offbox/specs/plain_metric.py"
    consumer_file = tmp_path / "serving/gallery/curve_styles.py"
    op = DeleteUnusedBaseOperation(
        target=_rewrite_target(target_file, "PrimaryValCurveMetric")
    )
    _assert_rejected_on_subpackage(
        tmp_path / "train_offbox/specs",
        op,
        excluded_consumer=consumer_file,
        expected_symbol="PrimaryValCurveMetric",
        expected_consumer_fragment="curve_styles.py",
    )

    snapshot = snapshot_from_paths(tmp_path / "train_offbox/specs", auto_context=False)
    with pytest.raises(CodemodPlanPreflightError, match="PrimaryValCurveMetric"):
        run_codemod(op, snapshot=snapshot, apply=True)
    assert "class PrimaryValCurveMetric" in target_file.read_text(encoding="utf-8")


def test_collapse_single_consumer_mixin_rejects_uncovered_sibling_package_consumer(
    tmp_path: Path,
) -> None:
    _write_tree(
        tmp_path,
        {
            "pyproject.toml": '[project]\nname = "demo-repo"\nversion = "0.1.0"\n',
            "serving/__init__.py": "",
            "serving/grading.py": (
                "class StepIsGradedMixin:\n"
                "    def is_graded(self) -> bool:\n"
                "        return True\n\n"
                "class RunStep(StepIsGradedMixin):\n"
                "    pass\n"
            ),
            "train_offbox/__init__.py": "",
            "train_offbox/probes/__init__.py": "",
            "train_offbox/probes/probe_receipt.py": (
                "from serving.grading import StepIsGradedMixin\n\n"
                "class ProbeReceipt(StepIsGradedMixin):\n"
                "    pass\n"
            ),
        },
    )
    target_file = tmp_path / "serving/grading.py"
    consumer_file = tmp_path / "train_offbox/probes/probe_receipt.py"
    op = CollapseSingleConsumerMixinOperation(
        target=_rewrite_target(target_file, "StepIsGradedMixin"),
    )
    _assert_rejected_on_subpackage(
        tmp_path / "serving",
        op,
        excluded_consumer=consumer_file,
        expected_symbol="StepIsGradedMixin",
        expected_consumer_fragment="probe_receipt.py",
    )


def test_delete_dead_private_function_rejects_uncovered_same_repo_consumer(
    tmp_path: Path,
) -> None:
    _write_tree(
        tmp_path,
        {
            "pyproject.toml": '[project]\nname = "demo-repo"\nversion = "0.1.0"\n',
            "train_offbox/__init__.py": "",
            "train_offbox/datasets/__init__.py": "",
            "train_offbox/datasets/self_study_summary.py": (
                "def _extract_prose_summary(text: str) -> str:\n"
                "    return text.strip()\n\n"
                "def public_entry() -> int:\n"
                "    return 1\n"
            ),
            "practice/__init__.py": "",
            "practice/self_study_tasks.py": (
                "from train_offbox.datasets.self_study_summary import _extract_prose_summary\n\n"
                "def run_task(text: str) -> str:\n"
                "    return _extract_prose_summary(text)\n"
            ),
        },
    )
    target_file = tmp_path / "train_offbox/datasets/self_study_summary.py"
    consumer_file = tmp_path / "practice/self_study_tasks.py"
    op = DeleteUnusedDeclarationOperation(
        target=_rewrite_target(target_file, "_extract_prose_summary")
    )
    _assert_rejected_on_subpackage(
        tmp_path / "train_offbox/datasets",
        op,
        excluded_consumer=consumer_file,
        expected_symbol="_extract_prose_summary",
        expected_consumer_fragment="self_study_tasks.py",
    )


def test_delete_unused_base_rejects_uncovered_relative_import_consumer(
    tmp_path: Path,
) -> None:
    _write_tree(
        tmp_path,
        {
            "pyproject.toml": '[project]\nname = "demo-repo"\nversion = "0.1.0"\n',
            "train_offbox/__init__.py": "",
            "train_offbox/specs/__init__.py": "",
            "train_offbox/specs/plain_metric.py": (
                "class PrimaryValCurveMetric:\n"
                "    pass\n\n"
                "class LossMetric(PrimaryValCurveMetric):\n"
                "    pass\n"
            ),
            "train_offbox/probes/__init__.py": "",
            "train_offbox/probes/probe_receipt.py": (
                "from ..specs.plain_metric import PrimaryValCurveMetric\n\n"
                "METRIC_BASE = PrimaryValCurveMetric\n"
            ),
        },
    )
    target_file = tmp_path / "train_offbox/specs/plain_metric.py"
    consumer_file = tmp_path / "train_offbox/probes/probe_receipt.py"
    op = DeleteUnusedBaseOperation(
        target=_rewrite_target(target_file, "PrimaryValCurveMetric")
    )
    _assert_rejected_on_subpackage(
        tmp_path / "train_offbox/specs",
        op,
        excluded_consumer=consumer_file,
        expected_symbol="PrimaryValCurveMetric",
        expected_consumer_fragment="probe_receipt.py",
    )


def test_delete_unused_base_succeeds_when_no_uncovered_same_repo_consumer(
    tmp_path: Path,
) -> None:
    _write_tree(
        tmp_path,
        {
            "pyproject.toml": '[project]\nname = "demo-repo"\nversion = "0.1.0"\n',
            "train_offbox/__init__.py": "",
            "train_offbox/specs/__init__.py": "",
            "train_offbox/specs/plain_metric.py": (
                "class PrimaryValCurveMetric:\n"
                "    pass\n\n"
                "class LossMetric(PrimaryValCurveMetric):\n"
                "    pass\n"
            ),
            "serving/__init__.py": "",
            "serving/other.py": "VALUE = 42\n",
        },
    )
    target_file = tmp_path / "train_offbox/specs/plain_metric.py"
    op = DeleteUnusedBaseOperation(
        target=_rewrite_target(target_file, "PrimaryValCurveMetric")
    )
    snapshot = snapshot_from_paths(tmp_path / "train_offbox/specs", auto_context=False)
    result = run_codemod(op, snapshot=snapshot, apply=True)
    assert result.applied
    assert "PrimaryValCurveMetric" not in target_file.read_text(encoding="utf-8")
