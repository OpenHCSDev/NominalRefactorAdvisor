"""Executable recipe that erases a path marked as the old one."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    PythonSourcePathDiscovery,
    PythonSourcePathPolicy,
)
from nominal_refactor_advisor.cache_checkout import CheckoutRelocation
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeSynthesizer,
    PrimaryEvidenceActionKeysMixin,
)
from nominal_refactor_advisor.refactors.target_deletion import (
    EraseDeadCompatibilityOperation,
)
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_target_selectors import SourceIndexTargetSelector
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import LegacyPathErasureConcept
from nominal_refactor_advisor.source_index import AstTargetNodeKind


class EnclosingProjectConsumers:
    """Consumers of a legacy declaration in sibling Python files outside the scanned
    roots (such as `tools/` or `tests/` when only `src/` was scanned)."""

    @classmethod
    def outside_scan(
        cls,
        snapshot: CodemodSourceSnapshot,
        target_file_path: str,
        name: str,
    ) -> tuple[tuple[str, int], ...]:
        target_path = Path(target_file_path)
        if not target_path.is_file():
            return ()
        root = cls._project_root(target_path)
        if root is None:
            return ()
        scanned_paths = cls._scanned_resolved_paths(snapshot)
        candidate_paths = snapshot.retained_operation_derivation(
            (cls, str(root)),
            lambda: PythonSourcePathDiscovery(
                root,
                PythonSourcePathPolicy(include_tests=True),
            ).paths(),
        )
        found: list[tuple[str, int]] = []
        for path in candidate_paths:
            resolved = path.resolve()
            if resolved in scanned_paths:
                continue
            try:
                source = resolved.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if name not in source:
                continue
            line = cls._first_reference_line(source, name)
            if line is not None:
                found.append((str(resolved), line))
        return tuple(found)

    @staticmethod
    def _project_root(target_path: Path) -> Path | None:
        pyproject = DeclaredRoot.nearest_pyproject(target_path)
        if pyproject is not None:
            return pyproject.parent.resolve()
        checkout = CheckoutRelocation.containing(target_path)
        if checkout is not None:
            return checkout.root.resolve()
        return None

    @classmethod
    def _scanned_resolved_paths(
        cls, snapshot: CodemodSourceSnapshot
    ) -> frozenset[Path]:
        return snapshot.retained_operation_derivation(
            (cls, "scanned_resolved_paths"),
            lambda: frozenset(
                Path(file_path).resolve()
                for file_path in snapshot.sources_by_file_path
            ),
        )

    @staticmethod
    def _first_reference_line(source: str, name: str) -> int | None:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return None
        earliest: int | None = None
        for node in ast.walk(tree):
            line: int | None = None
            match node:
                case ast.Name(id=found, lineno=lineno) if found == name:
                    line = lineno
                case ast.Attribute(attr=found, lineno=lineno) if found == name:
                    line = lineno
                case ast.ImportFrom(names=aliases, lineno=lineno) if any(
                    alias.name == name for alias in aliases
                ):
                    line = lineno
                case ast.keyword(arg=found, value=value) if found == name:
                    line = value.lineno
            if line is not None and (earliest is None or line < earliest):
                earliest = line
        return earliest


