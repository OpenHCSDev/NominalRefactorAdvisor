"""Detector for shadow-enum strategy hierarchies mirroring an existing Enum 1:1 (IMPL-2).

Paper1 Theorem 4.8 / IMPL-2: an `AutoRegisterMeta` / `KeyedAutoRegistry` / `ABC` strategy
hierarchy whose concrete leaves map 1:1 onto the members of an existing `Enum` via a class
attribute restates the enum's nominal case identity across `N + 1` extra classes and a
registry table. Fold stateless behavior directly onto the `Enum` and delete the shadow
hierarchy (`nra codemod collapse-shadow-enum-strategy`).
"""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.class_index import (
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
from nominal_refactor_advisor.models import MappingMetrics, RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_expression import LexicalValueReference

_ENUM_BASE_LEAF_NAMES: frozenset[str] = frozenset(
    {"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"}
)
_ENUM_VALUE_ATTR_NAMES: frozenset[str] = frozenset({"value"})


ShadowEnumLeafBinding = declare_record('ShadowEnumLeafBinding', [('leaf_symbol', 'str'), ('leaf_qualname', 'str'), ('leaf_file_path', 'str'), ('leaf_line', 'int'), ('enum_member_name', 'str')])


@dataclass(frozen=True)
class ShadowEnumStrategySite:
    """One shadow-enum strategy hierarchy mirroring an existing Enum."""

    base_symbol: str
    base_qualname: str
    base_file_path: str
    base_line: int
    enum_symbol: str
    enum_qualname: str
    enum_file_path: str
    enum_line: int
    key_attribute: str
    leaf_bindings: tuple[ShadowEnumLeafBinding, ...]
    intermediate_symbols: tuple[str, ...]
    total_enum_members: int
    is_stateless: bool
    is_same_file: bool
    is_registration_authority: bool

    @property
    def deleted_class_count(self) -> int:
        return 1 + len(self.intermediate_symbols) + len(self.leaf_bindings)

    def touched_file_paths(self) -> frozenset[str]:
        return frozenset(
            {
                self.base_file_path,
                self.enum_file_path,
                *(binding.leaf_file_path for binding in self.leaf_bindings),
            }
        )

    def describe(self) -> str:
        leaf_count = len(self.leaf_bindings)
        total = self.total_enum_members
        kind_label = "Stateless shadow-enum strategy" if self.is_stateless else "Shadow-enum strategy"
        action = (
            f"fold its methods directly onto `{self.enum_qualname}` and delete the "
            f"{self.deleted_class_count} shadow classes (`nra codemod collapse-shadow-enum-strategy`)"
            if self.is_stateless
            else (
                f"fold stateless dispatch onto `{self.enum_qualname}` (moving mutable state "
                f"to the owner) or remove the redundant `{self.enum_qualname}` key enum"
            )
        )
        return (
            f"{kind_label} `{self.base_qualname}` maps {leaf_count}/{total} concrete leaves 1:1 "
            f"onto `{self.enum_qualname}` via `{self.key_attribute}`; {action}."
        )

    def evidence(self) -> tuple[SourceLocation, ...]:
        return (
            SourceLocation(self.base_file_path, self.base_line, self.base_qualname),
            SourceLocation(self.enum_file_path, self.enum_line, self.enum_qualname),
            *(
                SourceLocation(
                    binding.leaf_file_path,
                    binding.leaf_line,
                    f"{binding.leaf_qualname}.{self.key_attribute}",
                )
                for binding in self.leaf_bindings[:4]
            ),
        )

    def metrics(self) -> MappingMetrics:
        return MappingMetrics(
            mapping_site_count=len(self.leaf_bindings),
            field_count=self.deleted_class_count,
            mapping_name=self.base_qualname,
            identity_field_names=(self.key_attribute,),
        )


def _enum_member_names(cls: CompactIndexedClass) -> frozenset[str] | None:
    direct_members = cls.direct_enum_member_names
    if len(direct_members) >= 2:
        return frozenset(direct_members)
    if any(base.rsplit(".", 1)[-1] in _ENUM_BASE_LEAF_NAMES for base in cls.declared_base_names):
        names = frozenset(
            name
            for name, expr_text in cls.direct_assignment_expressions
            if expr_text is not None and not name.startswith("_")
        )
        if len(names) >= 2:
            return names
    return None


def _enum_key_and_member(val: LexicalValueReference) -> tuple[str, str] | None:
    path = val.attribute_path
    if len(path) == 1:
        return val.root_name, path[0]
    if len(path) == 2:
        if path[1] in _ENUM_VALUE_ATTR_NAMES:
            return val.root_name, path[0]
        return f"{val.root_name}.{path[0]}", path[1]
    if len(path) == 3 and path[2] in _ENUM_VALUE_ATTR_NAMES:
        return f"{val.root_name}.{path[0]}", path[1]
    return None


def _has_stored_dataclass_fields(cls: CompactIndexedClass) -> bool:
    return bool(cls.own_dataclass_field_names)


def _is_registry_or_framework_root(cls: CompactIndexedClass) -> bool:
    return (
        cls.is_registration_authority
        or cls.declares_autoregister_meta
        or "__init_subclass__" in cls.method_names
    )


def _covers_enum_members(leaf_count: int, total_enum_members: int) -> bool:
    if leaf_count == total_enum_members:
        return True
    return total_enum_members >= 3 and leaf_count == total_enum_members - 1


def find_shadow_enum_strategies(
    class_index: CompactClassFamilyIndex,
) -> tuple[ShadowEnumStrategySite, ...]:
    """Find strategy hierarchies whose concrete leaves map 1:1 onto an existing Enum."""
    classes = class_index.classes_by_symbol
    prod_classes = {
        sym: cls
        for sym, cls in classes.items()
        if not PythonSourcePathPolicy.is_test_path(Path(cls.file_path))
    }

    enums_by_symbol: dict[str, tuple[CompactIndexedClass, frozenset[str]]] = {}
    enums_by_short: dict[str, list[str]] = {}
    for sym, cls in prod_classes.items():
        members = _enum_member_names(cls)
        if members is None:
            continue
        enums_by_symbol[sym] = (cls, members)
        enums_by_short.setdefault(cls.simple_name, []).append(sym)
        if "." in cls.qualname:
            enums_by_short.setdefault(cls.qualname, []).append(sym)
    if not enums_by_symbol:
        return ()

    descendants: dict[str, list[str]] = {}
    for sym in prod_classes:
        for anc in class_index.ancestor_symbols(sym):
            if anc in prod_classes:
                descendants.setdefault(anc, []).append(sym)

    concrete_leaves_by_base: dict[str, tuple[CompactIndexedClass, ...]] = {
        base_sym: tuple(
            prod_classes[desc_sym]
            for desc_sym in desc_syms
            if not descendants.get(desc_sym) and not prod_classes[desc_sym].is_abstract
        )
        for base_sym, desc_syms in descendants.items()
    }

    candidates: list[tuple[ShadowEnumStrategySite, frozenset[str], int]] = []
    for base_sym, base_cls in prod_classes.items():
        if base_sym in enums_by_symbol:
            continue
        leaves = concrete_leaves_by_base.get(base_sym)
        if not leaves or len(leaves) < 2:
            continue
        base_ancestors = class_index.ancestor_symbols(base_sym)
        if not base_cls.is_registration_authority and any(
            anc in prod_classes
            and _is_registry_or_framework_root(prod_classes[anc])
            and len(concrete_leaves_by_base.get(anc, ())) > len(leaves)
            for anc in base_ancestors
        ):
            continue
        if any(_has_stored_dataclass_fields(leaf) for leaf in leaves):
            continue

        attr_bindings: dict[tuple[str, str], list[ShadowEnumLeafBinding]] = {}
        for leaf in leaves:
            for decl in leaf.direct_member_declarations:
                ref = decl.value.lexical_reference
                if ref is None:
                    continue
                parsed_ref = _enum_key_and_member(ref)
                if parsed_ref is None:
                    continue
                enum_key, member_name = parsed_ref
                matching_enums = enums_by_short.get(enum_key)
                if not matching_enums:
                    continue
                chosen_enum: str | None = None
                for esym in matching_enums:
                    ecls, emembers = enums_by_symbol[esym]
                    if member_name not in emembers:
                        continue
                    if ecls.module_name == leaf.module_name:
                        chosen_enum = esym
                        break
                    if chosen_enum is None:
                        chosen_enum = esym
                if chosen_enum is None:
                    continue
                attr_bindings.setdefault((decl.name, chosen_enum), []).append(
                    ShadowEnumLeafBinding(
                        leaf_symbol=leaf.symbol,
                        leaf_qualname=leaf.qualname,
                        leaf_file_path=leaf.file_path,
                        leaf_line=leaf.line,
                        enum_member_name=member_name,
                    )
                )

        leaf_sym_set = frozenset(leaf.symbol for leaf in leaves)
        intermediates = tuple(
            sorted(
                desc_sym
                for desc_sym in descendants[base_sym]
                if desc_sym not in leaf_sym_set
            )
        )
        is_stateless = all(
            "__init__" not in leaf.method_names and not leaf.init_attribute_annotations
            for leaf in leaves
        ) and "__init__" not in base_cls.method_names
        for (attr_name, enum_sym), bindings in attr_bindings.items():
            if len(bindings) != len(leaves):
                continue
            member_names = {binding.enum_member_name for binding in bindings}
            if len(member_names) != len(leaves):
                continue
            enum_cls, emembers = enums_by_symbol[enum_sym]
            if not _covers_enum_members(len(leaves), len(emembers)):
                continue
            is_same_file = (
                enum_cls.file_path == base_cls.file_path
                and all(leaf.file_path == base_cls.file_path for leaf in leaves)
                and all(
                    prod_classes[inter].file_path == base_cls.file_path
                    for inter in intermediates
                )
            )
            site = ShadowEnumStrategySite(
                base_symbol=base_cls.symbol,
                base_qualname=base_cls.qualname,
                base_file_path=base_cls.file_path,
                base_line=base_cls.line,
                enum_symbol=enum_cls.symbol,
                enum_qualname=enum_cls.qualname,
                enum_file_path=enum_cls.file_path,
                enum_line=enum_cls.line,
                key_attribute=attr_name,
                leaf_bindings=tuple(
                    sorted(bindings, key=lambda b: (b.enum_member_name, b.leaf_symbol))
                ),
                intermediate_symbols=intermediates,
                total_enum_members=len(emembers),
                is_stateless=is_stateless,
                is_same_file=is_same_file,
                is_registration_authority=base_cls.is_registration_authority,
            )
            candidates.append((site, leaf_sym_set, len(base_ancestors)))

    if not candidates:
        return ()

    # Deduplicate chains with identical (leaf_set, key_attribute, enum_symbol):
    # prefer the outermost registration authority (e.g. ProjectionStrategy over Float32ProjectionStrategy),
    # otherwise the most-specific base closest to the leaves.
    by_exact: dict[tuple[frozenset[str], str, str], list[tuple[ShadowEnumStrategySite, frozenset[str], int]]] = {}
    for entry in candidates:
        site, leaf_set, _depth = entry
        by_exact.setdefault((leaf_set, site.key_attribute, site.enum_symbol), []).append(entry)

    deduped = [
        max(
            group,
            key=lambda item: (
                item[0].is_registration_authority,
                -item[2] if item[0].is_registration_authority else item[2],
                item[0].base_symbol,
            ),
        )
        for group in by_exact.values()
    ]

    # Drop strict-subset intermediates under a covering base for the same (key_attribute, enum_symbol).
    final_sites = [
        site
        for site, leaf_set, _depth in deduped
        if not any(
            other_site is not site
            and other_site.key_attribute == site.key_attribute
            and other_site.enum_symbol == site.enum_symbol
            and leaf_set < other_leaf_set
            for other_site, other_leaf_set, _other_depth in deduped
        )
    ]
    return tuple(
        sorted(final_sites, key=lambda site: (site.base_file_path, site.base_line, site.base_symbol))
    )


class ShadowEnumStrategyDetector(
    CompactClassRepositoryCandidateDetector[ShadowEnumStrategySite],
):
    """Flag AutoRegisterMeta / KeyedAutoRegistry / ABC hierarchies mirroring an Enum 1:1 (P167)."""

    detector_id = "shadow_enum_strategy"
    finding_spec = finding_spec_template(
        PatternId.SHADOW_ENUM_STRATEGY,
        "Shadow-enum strategy hierarchy mirrors an existing Enum 1:1 (IMPL-2)",
        "A strategy hierarchy whose concrete leaves map 1:1 onto an existing Enum via a "
        "class-attribute key restates the Enum's nominal cases across N+1 classes and a "
        "lookup registry. Fold stateless methods directly onto the Enum and delete the shadow "
        "hierarchy (`nra codemod collapse-shadow-enum-strategy`).",
        "behavior owned directly on the Enum with the shadow strategy hierarchy deleted",
        "strategy hierarchy whose concrete leaves map 1:1 onto an existing Enum",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION, CapabilityTag.TYPE_LINEAGE),
        (ObservationTag.CLASS_FAMILY,),
    )
    finding_renderer = CandidateFindingRenderer(
        summary=lambda candidate: candidate.describe(),
        evidence=lambda candidate: candidate.evidence(),
        metrics=lambda candidate: candidate.metrics(),
    )

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[ShadowEnumStrategySite, ...]:
        del config
        return find_shadow_enum_strategies(context.class_index)

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        in_scope_paths = frozenset(
            module.file_path for module in modules if includes_path(module.path)
        )
        if not in_scope_paths:
            return []
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        candidates = tuple(
            site
            for site in find_shadow_enum_strategies(class_index)
            if site.touched_file_paths() & in_scope_paths
        )
        return self._normalize_findings(
            [self._finding_for_candidate(candidate) for candidate in candidates],
            config,
        )


__all__ = (
    "ShadowEnumLeafBinding",
    "ShadowEnumStrategyDetector",
    "ShadowEnumStrategySite",
    "find_shadow_enum_strategies",
)
