"""Declaration-derived analysis of redundant ``FindingSpec`` call fields."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace

from nominal_refactor_advisor.ast_projection import (
    CallKeywords,
    ExpressionReference,
    NamedKeyword,
    StatementValues,
    single_name_targets,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._base import (
    FindingSpecConstructionCandidate,
    FindingSpecFactory,
    FindingSpecSemanticDefaults,
    FindingSpecSemanticField,
    FindingSpecSemanticValue,
    finding_spec_factory_for_constructor_name,
    finding_spec_factory_for_defaults,
)


@dataclass(frozen=True)
class FindingSpecSemanticKeyword:
    """One recognized semantic field and value in a ``FindingSpec`` call."""

    field: FindingSpecSemanticField
    value_name: str | None
    semantic_value: FindingSpecSemanticValue | None

    @classmethod
    def from_named_keyword(
        cls,
        keyword: NamedKeyword,
    ) -> FindingSpecSemanticKeyword | None:
        field = FindingSpecSemanticField.from_keyword_name(keyword.name)
        if field is None:
            return None
        value_name = ExpressionReference.decoded(keyword.value).terminal_name
        return cls(
            field=field,
            value_name=value_name,
            semantic_value=(
                None
                if value_name is None
                else field.semantic_value_from_import_name(value_name)
            ),
        )

    def apply_override(
        self, defaults: FindingSpecSemanticDefaults
    ) -> FindingSpecSemanticDefaults:
        if self.semantic_value is None:
            return defaults
        return replace(defaults, **{self.field.value: self.semantic_value})

    def is_redundant_against(self, defaults: FindingSpecSemanticDefaults) -> bool:
        return (
            self.semantic_value is not None
            and self.value_name is not None
            and self.semantic_value == defaults.value_for_field(self.field)
        )

    @property
    def redundant_value_name(self) -> str:
        assert self.value_name is not None
        return self.value_name


@dataclass(frozen=True)
class FindingSpecSemanticKeywords:
    """Typed semantic keyword projection for one ``FindingSpec`` call."""

    items: tuple[FindingSpecSemanticKeyword, ...]

    @classmethod
    def from_keywords(
        cls,
        keywords: tuple[ast.keyword, ...] | list[ast.keyword],
    ) -> FindingSpecSemanticKeywords:
        return cls(
            tuple(
                semantic_keyword
                for keyword in CallKeywords.of(keywords).named
                if (
                    semantic_keyword := FindingSpecSemanticKeyword.from_named_keyword(
                        keyword
                    )
                )
                is not None
            )
        )

    def defaults_over(
        self,
        defaults: FindingSpecSemanticDefaults,
    ) -> FindingSpecSemanticDefaults:
        resolved = defaults
        for semantic_keyword in self.items:
            resolved = semantic_keyword.apply_override(resolved)
        return resolved

    def redundant_against(
        self,
        defaults: FindingSpecSemanticDefaults,
    ) -> tuple[FindingSpecSemanticKeyword, ...]:
        return tuple(
            keyword for keyword in self.items if keyword.is_redundant_against(defaults)
        )


@dataclass(frozen=True)
class FindingSpecCallSemantics:
    """Nominal interpretation of one recognized ``FindingSpec`` constructor call."""

    constructor_name: str
    factory: FindingSpecFactory
    keywords: FindingSpecSemanticKeywords

    @classmethod
    def from_call(cls, node: ast.Call) -> FindingSpecCallSemantics | None:
        constructor_name = ExpressionReference.decoded(node.func).terminal_name
        factory = (
            None
            if constructor_name is None
            else finding_spec_factory_for_constructor_name(constructor_name)
        )
        if factory is None:
            return None
        keywords = FindingSpecSemanticKeywords.from_keywords(node.keywords)
        return cls(constructor_name, factory, keywords)

    @property
    def recommended_factory(self) -> FindingSpecFactory | None:
        return finding_spec_factory_for_defaults(
            self.keywords.defaults_over(self.factory.semantic_defaults)
        )

    def candidate(
        self,
        module: ParsedModule,
        node: ast.Call,
    ) -> FindingSpecConstructionCandidate | None:
        recommended_factory = self.recommended_factory
        if recommended_factory is None:
            return None
        redundant_keywords = self.keywords.redundant_against(
            recommended_factory.semantic_defaults
        )
        return FindingSpecConstructionCandidate(
            file_path=module.file_path,
            line=node.lineno,
            constructor_name=self.constructor_name,
            recommended_builder_name=recommended_factory.builder_name,
            redundant_keyword_names=tuple(
                keyword.field.value for keyword in redundant_keywords
            ),
            redundant_keyword_values=tuple(
                keyword.redundant_value_name for keyword in redundant_keywords
            ),
        )


class FindingSpecConstructionCandidateCollector:
    """Collect direct spec construction through its typed semantic interpretation."""

    @staticmethod
    def candidate(
        module: ParsedModule,
        node: ast.Call,
    ) -> tuple[FindingSpecConstructionCandidate, ...]:
        semantics = FindingSpecCallSemantics.from_call(node)
        if semantics is None:
            return ()
        candidate = semantics.candidate(module, node)
        return () if candidate is None else (candidate,)

    @classmethod
    def collect(
        cls,
        module: ParsedModule,
    ) -> tuple[FindingSpecConstructionCandidate, ...]:
        return tuple(
            candidate
            for node in module.module.body
            if isinstance(node, ast.ClassDef)
            for _target, assigned in StatementValues.keyed(
                (target, statement)
                for statement in node.body
                if isinstance(statement, ast.Assign | ast.AnnAssign)
                for target in single_name_targets(statement)
                if target.id == "finding_spec"
            ).supplied
            if isinstance(assigned.value, ast.Call)
            for candidate in cls.candidate(module, assigned.value)
        )
