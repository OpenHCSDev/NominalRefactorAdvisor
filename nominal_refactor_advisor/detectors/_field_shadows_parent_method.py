"""Detect subclass fields and class attributes that shadow non-property ancestor methods."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.annotation_semantics import (
    NOMINAL_ANNOTATION_SOURCE_AUTHORITY,
)
from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.class_index import (
    CompactCallableMemberDeclaration,
    CompactClassFamilyIndex,
    CompactIndexedClass,
)
from nominal_refactor_advisor.detectors._base import (
    CandidateFindingRenderer,
    CompactClassRepositoryCandidateDetector,
    CompactClassRepositoryContext,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


@dataclass(frozen=True)
class FieldShadowsParentMethodSite:
    """One subclass attribute/field declaration shadowing a non-property ancestor method."""

    subclass_file_path: str
    subclass_qualname: str
    field_line: int
    member_name: str
    member_kind_label: str
    ancestor_file_path: str
    ancestor_qualname: str
    ancestor_method_line: int
    ancestor_method_kind_label: str
    ancestor_is_abstract: bool

    def summary(self) -> str:
        ancestor_kind = (
            "`@abstractmethod`"
            if self.ancestor_is_abstract
            else self.ancestor_method_kind_label
        )
        suffix = (
            ", or declare the ancestor hook as `@property` if data access is intended."
            if self.ancestor_is_abstract
            else "."
        )
        return (
            f"`{self.subclass_qualname}.{self.member_name}` ({self.member_kind_label}) "
            f"shadows ancestor {ancestor_kind} `{self.ancestor_qualname}.{self.member_name}` "
            f"(causes `TypeError: ... is not callable` on method dispatch); rename the field "
            f"or the ancestor method (`nra codemod rename-member --shadow-only "
            f"{self.subclass_file_path} {self.subclass_qualname} {self.member_name} <new_name>`){suffix}"
        )

    def evidence(self) -> tuple[SourceLocation, ...]:
        primary = SourceLocation(
            self.subclass_file_path,
            self.field_line,
            f"{self.subclass_qualname}.{self.member_name}",
        )
        if not self.ancestor_file_path:
            return (primary,)
        return (
            primary,
            SourceLocation(
                self.ancestor_file_path,
                self.ancestor_method_line,
                f"{self.ancestor_qualname}.{self.member_name}",
            ),
        )

    def sort_key(self) -> tuple[str, int, str, str]:
        return (
            self.subclass_file_path,
            self.field_line,
            self.subclass_qualname,
            self.member_name,
        )


def _is_dunder_name(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def _is_ignored_member_name(
    name: str,
    own_callables: frozenset[str],
    seen: Mapping[str, tuple[int, str]],
) -> bool:
    if name in seen or name in own_callables:
        return True
    return _is_dunder_name(name)


def _own_non_callable_members(
    indexed: CompactIndexedClass,
) -> tuple[tuple[str, int, str], ...]:
    """Return `(name, line, kind_label)` for non-callable own fields/attributes on `indexed`."""

    own_callables = frozenset(
        decl.name for decl in indexed.callable_member_declarations
    )
    semantic_dc_fields = {
        field_decl.name: field_decl.line
        for field_decl in indexed.dataclass_declaration.fields
        if field_decl.role.contributes_semantic_field
    }
    direct_by_name = {
        decl.name: decl for decl in indexed.direct_member_declarations
    }
    candidates: dict[str, tuple[int, str]] = {}

    for name, field_line in semantic_dc_fields.items():
        if _is_ignored_member_name(name, own_callables, candidates):
            continue
        direct = direct_by_name.get(name)
        if direct is not None and not direct.is_proved_non_callable_binding:
            continue
        candidates[name] = (field_line, "dataclass field")

    for decl in indexed.direct_member_declarations:
        name = decl.name
        if _is_ignored_member_name(name, own_callables, candidates):
            continue
        if decl.is_proved_non_callable_binding:
            candidates[name] = (decl.line, "class attribute")

    for attr_name, annotation_source in indexed.init_attribute_annotations:
        if _is_ignored_member_name(attr_name, own_callables, candidates):
            continue
        if not NOMINAL_ANNOTATION_SOURCE_AUTHORITY.annotation_allows_callable(
            annotation_source
        ):
            candidates[attr_name] = (indexed.line, "`__init__` attribute")

    return tuple(
        (name, line, kind_label)
        for name, (line, kind_label) in sorted(candidates.items())
    )


def _ancestor_declarations(
    class_index: CompactClassFamilyIndex,
    symbol: str,
) -> tuple[CompactIndexedClass, ...]:
    prefix = class_index.declared_mro_authority.lookup_prefix(symbol)
    if len(prefix) > 1:
        return prefix[1:]
    return tuple(
        ancestor
        for anc_symbol in class_index.ancestor_symbols(symbol)
        if (ancestor := class_index.class_for(anc_symbol)) is not None
    )


def _ancestor_callable_by_name(
    ancestor: CompactIndexedClass,
    cache: dict[str, dict[str, CompactCallableMemberDeclaration]],
) -> dict[str, CompactCallableMemberDeclaration]:
    cached = cache.get(ancestor.symbol)
    if cached is not None:
        return cached
    mapping = {
        decl.name: decl for decl in ancestor.callable_member_declarations
    }
    cache[ancestor.symbol] = mapping
    return mapping


def _ancestor_data_names(
    ancestor: CompactIndexedClass,
    cache: dict[str, frozenset[str]],
) -> frozenset[str]:
    cached = cache.get(ancestor.symbol)
    if cached is not None:
        return cached
    names = frozenset(
        (
            *(decl.name for decl in ancestor.direct_member_declarations),
            *(
                field_decl.name
                for field_decl in ancestor.dataclass_declaration.fields
                if field_decl.role.contributes_semantic_field
            ),
            *(name for name, _ in ancestor.init_attribute_annotations),
        )
    )
    cache[ancestor.symbol] = names
    return names


def _find_shadowed_ancestor_method(
    member_name: str,
    ancestors: Sequence[CompactIndexedClass],
    callable_cache: dict[str, dict[str, CompactCallableMemberDeclaration]],
    data_cache: dict[str, frozenset[str]],
) -> tuple[CompactIndexedClass, CompactCallableMemberDeclaration, str] | None:
    for ancestor in ancestors:
        callable_decl = _ancestor_callable_by_name(ancestor, callable_cache).get(
            member_name
        )
        if callable_decl is not None:
            kind_label = callable_decl.non_property_kind_label()
            if kind_label is None:
                return None
            return (ancestor, callable_decl, kind_label)
        if member_name in _ancestor_data_names(ancestor, data_cache):
            # An intermediate ancestor already declared this data attribute and owns
            # any shadow finding against deeper ancestors; do not re-report every leaf.
            return None
    return None


def _in_focused_symbols(
    class_index: CompactClassFamilyIndex,
    symbol: str,
    focused_symbols: frozenset[str],
) -> bool:
    if symbol in focused_symbols:
        return True
    return any(
        anc_symbol in focused_symbols
        for anc_symbol in class_index.ancestor_symbols(symbol)
    )


def find_field_shadows_parent_method(
    class_index: CompactClassFamilyIndex,
    *,
    target_symbols: frozenset[str] | None = None,
) -> tuple[FieldShadowsParentMethodSite, ...]:
    """Find subclass fields and class attributes shadowing non-property ancestor methods."""

    if target_symbols is not None and not target_symbols:
        return ()

    callable_cache: dict[str, dict[str, CompactCallableMemberDeclaration]] = {}
    data_cache: dict[str, frozenset[str]] = {}
    sites: list[FieldShadowsParentMethodSite] = []

    for symbol, indexed in sorted(class_index.classes_by_symbol.items()):
        if target_symbols is not None and not _in_focused_symbols(
            class_index, symbol, target_symbols
        ):
            continue
        if not indexed.base_references:
            continue
        own_members = _own_non_callable_members(indexed)
        if not own_members:
            continue
        ancestors = _ancestor_declarations(class_index, symbol)
        if not ancestors:
            continue
        for member_name, field_line, member_kind_label in own_members:
            matched = _find_shadowed_ancestor_method(
                member_name, ancestors, callable_cache, data_cache
            )
            if matched is None:
                continue
            ancestor, callable_decl, ancestor_kind_label = matched
            sites.append(
                FieldShadowsParentMethodSite(
                    subclass_file_path=indexed.file_path,
                    subclass_qualname=indexed.qualname,
                    field_line=field_line,
                    member_name=member_name,
                    member_kind_label=member_kind_label,
                    ancestor_file_path=ancestor.file_path,
                    ancestor_qualname=ancestor.qualname,
                    ancestor_method_line=callable_decl.line,
                    ancestor_method_kind_label=ancestor_kind_label,
                    ancestor_is_abstract=member_name in ancestor.abstract_method_names,
                )
            )
    sites.sort(key=FieldShadowsParentMethodSite.sort_key)
    return tuple(sites)


class FieldShadowsParentMethodDetector(
    CompactClassRepositoryCandidateDetector[FieldShadowsParentMethodSite],
):
    """Subclass dataclass field, class attribute, or `__init__` attribute shadowing an ancestor method."""

    finding_spec = finding_spec_template(
        PatternId.FIELD_SHADOWS_PARENT_METHOD,
        "Subclass field or class attribute shadows ancestor method in C3 MRO (IDEN-2)",
        "A subclass declares a dataclass field, non-callable class attribute, or annotated "
        "`__init__` attribute with the same name as a non-property method (`def`, `@classmethod`, "
        "`@staticmethod`, concrete or `@abstractmethod`) on an ancestor class, replacing the "
        "callable with data and crashing callers with `TypeError: ... is not callable`.",
        "rename the subclass field (`nra codemod rename-member --shadow-only`) or the ancestor method (`nra codemod rename-member`), "
        "or declare the ancestor hook as `@property` if non-call attribute access is intended",
        "subclass non-callable member shadowing a non-property ancestor method in declared C3 MRO",
        (CapabilityTag.MRO_ORDERING, CapabilityTag.PROVENANCE),
        (ObservationTag.CLASS_FAMILY,),
    )
    finding_renderer = CandidateFindingRenderer(
        summary=lambda candidate: candidate.summary(),
        evidence=lambda candidate: candidate.evidence(),
    )

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[FieldShadowsParentMethodSite, ...]:
        del config
        return find_field_shadows_parent_method(
            context.class_index,
            target_symbols=context.focused_class_symbols,
        )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules or all("class " not in m.source for m in target_modules):
            return []
        target_paths = frozenset(m.file_path for m in target_modules)
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        target_symbols = frozenset(
            symbol
            for symbol, indexed in class_index.classes_by_symbol.items()
            if indexed.file_path in target_paths
        )
        if not target_symbols:
            return []
        candidates = find_field_shadows_parent_method(
            class_index,
            target_symbols=target_symbols,
        )
        return self._normalize_findings(
            [self._finding_for_candidate(candidate) for candidate in candidates],
            config,
        )


__all__ = (
    "FieldShadowsParentMethodDetector",
    "FieldShadowsParentMethodSite",
    "find_field_shadows_parent_method",
)
