"""The defaults a class body gives its annotated fields."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import ast

from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.foreign_family import AnnotatedAssignment


@dataclass(frozen=True)
class ClassFieldDefaults:
    """Each annotated field a class body declares, with the expression it defaults to;
    a field declared with no value maps to nothing."""

    snapshot: CodemodSourceSnapshot
    file_path: str
    qualname: str

    @cached_property
    def by_field(self) -> dict[str, ast.expr | None]:
        body = ResolvedClassTarget.from_rewrite_target(
            self.snapshot, SourceRewriteTarget.for_symbol(self.file_path, self.qualname)
        ).node.body
        return {
            name: statement.value
            for statement in AnnotatedAssignment.within(body)
            if (name := ExpressionReference.decoded(statement.target).identifier) is not None
        }

    @cached_property
    def annotation_text(self) -> dict[str, str]:
        """Each annotated field's annotation, as its source spells it."""

        target = ResolvedClassTarget.from_rewrite_target(
            self.snapshot, SourceRewriteTarget.for_symbol(self.file_path, self.qualname)
        )
        source = self.snapshot.sources_by_file_path[self.file_path]
        return {
            name: ast.get_source_segment(source, statement.annotation) or ast.unparse(statement.annotation)
            for statement in AnnotatedAssignment.within(target.node.body)
            if (name := ExpressionReference.decoded(statement.target).identifier) is not None
        }

    def without_default(self, fields: frozenset[str]) -> tuple[str, ...]:
        """The given fields this body declares with no value."""
        return tuple((name for name, value in self.by_field.items() if name in fields and value is None))
