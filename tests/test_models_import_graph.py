"""Guard against `models.py` back-importing `codemod_runtime` into a giant mypy SCC."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.models import (
    CoveredReferenceRewrites,
    DeclarationReferenceMetrics,
    StoppedReferenceRewrites,
)
from nominal_refactor_advisor.needed_input import NeededInput


class _NraImportCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.imported: set[str] = set()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.startswith("nominal_refactor_advisor"):
                self.imported.add(alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        if module.startswith("nominal_refactor_advisor"):
            self.imported.add(module)


def test_models_does_not_import_codemod_runtime() -> None:
    models_path = (
        Path(__file__).resolve().parent.parent / "nominal_refactor_advisor" / "models.py"
    )
    collector = _NraImportCollector()
    collector.visit(ast.parse(models_path.read_text(encoding="utf-8")))
    assert "nominal_refactor_advisor.codemod_runtime" not in collector.imported


def test_uncarried_evaluation_dispatches_via_callbacks() -> None:
    def reject(
        reason: str, needs: tuple[NeededInput, ...]
    ) -> tuple[str, str, tuple[NeededInput, ...]]:
        return ("rejected", reason, needs)

    def cover(reason: str) -> tuple[str, str, tuple[NeededInput, ...]]:
        return ("covered", reason, ())

    base_res = DeclarationReferenceMetrics().uncarried_evaluation(reject=reject, cover=cover)
    assert base_res[0] == "rejected"
    assert base_res[2] == (NeededInput.SOURCE_CHANGE,)

    stopped_res = StoppedReferenceRewrites(site_kinds=("flattened",)).uncarried_evaluation(
        reject=reject, cover=cover
    )
    assert stopped_res[0] == "rejected"
    assert "flattened" in stopped_res[1]

    covered_res = CoveredReferenceRewrites(
        carriers=(("member", "a.py:10"),)
    ).uncarried_evaluation(reject=reject, cover=cover)
    assert covered_res == ("covered", "the member rewrite carried at a.py:10", ())
