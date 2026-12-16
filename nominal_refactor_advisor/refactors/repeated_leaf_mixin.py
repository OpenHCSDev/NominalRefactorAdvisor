"""Detect and hoist capability mixins repeated across leaf subclasses onto their shared base.

Paper 1 Proposition 4.2 & Theorem 4.14: when subclasses of a shared base manually repeat
a mixin parent, hoisting the mixin once onto the owning base removes every manual leaf
copy and keeps future subclasses covered automatically without introducing import cycles.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.ast_tools import (
    ParsedModule,
    PythonSourcePathPolicy,
    collect_family_items,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.class_mro import DeclarationMroType, NativeMroBase
from nominal_refactor_advisor.class_symbols import referenced_bases
from nominal_refactor_advisor.declared_c3 import DeclaredC3
from nominal_refactor_advisor.codemod_declaration_source import (
    ClassHeaderSpanSourceAuthority,
)
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordArrayValueCodec,
    PayloadRecordValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import (
    CodemodSelectorContext,
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit
from nominal_refactor_advisor.models import (
    MappingMetrics,
    RefactorFinding,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import RepeatedLeafMixinConcept
from nominal_refactor_advisor.refactors.class_attribute_reads import BasesReaders
from nominal_refactor_advisor.refactors.class_base import ClassAuthorityReferenceProof
from nominal_refactor_advisor.refactors.class_creation import ClassCreationProof
from nominal_refactor_advisor.refactors.class_overlap import (
    OverlapClass,
    _has_super_call,
    _line_difference_edits,
    in_order_edits,
    obsolete_import_edits,
    require_static_c3,
    source_rewrite_target,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeSynthesizer,
    PrimaryEvidenceActionKeysMixin,
)
from nominal_refactor_advisor.refactors.module_move import (
    RelocateSymbolsToModuleOperation,
)
from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.source_location import SourceLocation

_LIFECYCLE_MEMBER_NAMES = frozenset(
    (
        "__init__",
        "__new__",
        "__init_subclass__",
        "__post_init__",
        "__slots__",
        "__call__",
    )
)
_MIN_PURE_MIXIN_MEMBERS = 2


class _PlainBaseExprCheck(ast.NodeVisitor):
    """Verify a base expression is a plain name or dotted attribute chain."""

    def __init__(self) -> None:
        self.is_plain = False

    def visit_Name(self, node: ast.Name) -> None:
        del node
        self.is_plain = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        del node
        self.is_plain = True


def _is_plain_base_expression(node: ast.expr) -> bool:
    check = _PlainBaseExprCheck()
    check.visit(node)
    return check.is_plain


def _class_member_names(indexed: CompactIndexedClass) -> frozenset[str]:
    return frozenset(
        (
            *(decl.name for decl in indexed.direct_member_declarations),
            *indexed.method_names,
            *(decl.name for decl in indexed.body_declarations),
        )
    )


def _mixin_lineage_member_names(
    class_index: CompactClassFamilyIndex,
    mixin_symbol: str,
) -> frozenset[str]:
    classes = class_index.classes_by_symbol
    names: set[str] = set()
    for symbol in (mixin_symbol, *class_index.ancestor_symbols(mixin_symbol)):
        cls = classes.get(symbol)
        if cls is not None:
            names.update(_class_member_names(cls))
    return frozenset(names)


def _jumps_ahead(
    other: str,
    anchor: str,
    before_pos: Mapping[str, int],
    after_pos: Mapping[str, int],
) -> bool:
    """`other` followed `anchor` in the MRO before and precedes it after."""

    if other not in after_pos:
        return False
    return before_pos[anchor] < before_pos[other] and after_pos[other] < after_pos[anchor]


def _first_changed_lookup(
    class_index: CompactClassFamilyIndex,
    affected: tuple[str, ...],
    before_mros: Mapping[str, tuple[str, ...]],
    after_mros: Mapping[str, tuple[str, ...]],
    *,
    mixin_symbol: str,
    covered_symbols: frozenset[str],
    snapshot: CodemodSourceSnapshot | None = None,
) -> str | None:
    """The first affected class for which hoisting `mixin_symbol` onto `base` changes an
    inherited member lookup winner, lets an opaque external base jump ahead of `mixin`,
    or reorders the MRO across a `super()`-calling class (Paper 1 Thm 4.17); None when
    every affected class keeps them. A class that lacked a member may gain it."""

    classes = class_index.classes_by_symbol
    covered_lineage: set[str] = set(covered_symbols)
    for leaf in covered_symbols:
        covered_lineage.update(class_index.descendant_symbols(leaf))
    mixin_lineage = frozenset((mixin_symbol, *class_index.ancestor_symbols(mixin_symbol)))
    mixin_members = _mixin_lineage_member_names(class_index, mixin_symbol)
    member_cache: dict[str, frozenset[str]] = {}
    super_cache: dict[str, bool] = {}

    def _members_of(sym: str) -> frozenset[str]:
        cached = member_cache.get(sym)
        if cached is None:
            cls = classes.get(sym)
            cached = _class_member_names(cls) if cls is not None else frozenset()
            member_cache[sym] = cached
        return cached

    def _calls_super(sym: str) -> bool:
        if snapshot is None or sym not in classes:
            return False
        cached = super_cache.get(sym)
        if cached is None:
            cached = _has_super_call(OverlapClass.for_symbol(snapshot, sym).node)
            super_cache[sym] = cached
        return cached

    for sym in affected:
        before_mro = before_mros[sym]
        after_mro = after_mros[sym]
        all_names: set[str] = set()
        for anc in before_mro:
            all_names.update(_members_of(anc))
        for anc in after_mro:
            all_names.update(_members_of(anc))
        is_covered = sym in covered_lineage
        for name in all_names:
            was = next((anc for anc in before_mro if name in _members_of(anc)), None)
            becomes = next((anc for anc in after_mro if name in _members_of(anc)), None)
            if is_covered:
                if was != becomes:
                    return sym
            elif was is not None and becomes != was:
                return sym

        before_pos = {item: idx for idx, item in enumerate(before_mro)}
        after_pos = {item: idx for idx, item in enumerate(after_mro)}
        if mixin_members:
            for m_anc in mixin_lineage:
                if m_anc not in before_pos or m_anc not in after_pos:
                    continue
                opaque_bases = tuple(
                    other
                    for other in before_mro
                    if other not in classes and other != NativeMroBase.OBJECT.value
                )
                if any(
                    _jumps_ahead(other, m_anc, before_pos, after_pos)
                    for other in opaque_bases
                ):
                    return sym

        if snapshot is not None:
            common = tuple(item for item in before_mro if item in after_pos)
            for left_idx in range(len(common)):
                left = common[left_idx]
                for right_idx in range(left_idx + 1, len(common)):
                    right = common[right_idx]
                    if after_pos[right] < after_pos[left]:
                        if _calls_super(left) or _calls_super(right):
                            return sym
    return None


def _detector_hoist_mro_is_sound(
    class_index: CompactClassFamilyIndex,
    base_symbol: str,
    mixin_symbol: str,
    covered_symbols: frozenset[str],
    *,
    prepend: bool,
) -> bool:
    """Check whether hoisting `mixin_symbol` onto `base_symbol` keeps a valid C3 MRO
    and unchanged member lookup winners across `base_symbol` and all its descendants."""

    classes = class_index.classes_by_symbol
    authority = class_index.declared_mro_authority
    mixin_mro = authority.resolve(mixin_symbol).mro_type
    if mixin_mro is None:
        return False
    affected = tuple(
        sym
        for sym in (base_symbol, *class_index.descendant_symbols(base_symbol))
        if sym in classes
    )
    affected_set = frozenset(affected)
    orig_types: dict[str, DeclarationMroType[CompactIndexedClass]] = {}
    for sym in affected:
        resolved = authority.resolve(sym).mro_type
        if resolved is None:
            return False
        orig_types[sym] = resolved

    built: dict[str, type] = {}

    def _resolve_after(sym: str) -> type:
        if sym in built:
            return built[sym]
        orig = orig_types[sym]
        mapped_bases = tuple(
            _resolve_after(b.declaration.symbol)
            if isinstance(b, DeclarationMroType) and b.declaration.symbol in affected_set
            else b
            for b in orig.__bases__
        )
        if sym == base_symbol:
            new_bases = (
                (mixin_mro, *mapped_bases)
                if prepend
                else (*mapped_bases, mixin_mro)
            )
        elif sym in covered_symbols:
            new_bases = tuple(
                b
                for b in mapped_bases
                if not (
                    isinstance(b, DeclarationMroType)
                    and b.declaration.symbol == mixin_symbol
                )
            ) or (object,)
        else:
            new_bases = mapped_bases
        built_cls = DeclarationMroType.from_declaration(classes[sym], new_bases)
        built[sym] = built_cls
        return built_cls

    try:
        for sym in affected:
            _resolve_after(sym)
    except TypeError:
        return False

    before_mros = {
        sym: tuple(DeclaredC3.entry_symbol(entry) for entry in orig_types[sym].__mro__)
        for sym in affected
    }
    after_mros = {
        sym: tuple(DeclaredC3.entry_symbol(entry) for entry in built[sym].__mro__)
        for sym in affected
    }
    return (
        _first_changed_lookup(
            class_index,
            affected,
            before_mros,
            after_mros,
            mixin_symbol=mixin_symbol,
            covered_symbols=covered_symbols,
        )
        is None
    )


def _identity_discriminated_names(
    projections: Iterable[CompactModuleClassProjection],
) -> frozenset[str]:
    """Class simple names referenced in identity-distinguishing contexts (isinstance/issubclass/match/key)."""

    names: set[str] = set()
    for projection in projections:
        for ref in projection.class_references:
            if ref.role.distinguishes_identity and ref.reference_parts:
                names.add(ref.reference_parts[-1])
        for guard in projection.exact_type_guards:
            if guard.type_reference_parts:
                names.add(guard.type_reference_parts[-1])
    return frozenset(names)


@ScanCache.cached
def _identity_discriminated_names_for_modules(
    modules: tuple[ParsedModule, ...],
) -> frozenset[str]:
    names: set[str] = set()
    for module in modules:
        for proj in collect_family_items(
            module, CompactModuleClassProjectionFamily
        ):
            for ref in proj.class_references:
                if ref.role.distinguishes_identity and ref.reference_parts:
                    names.add(ref.reference_parts[-1])
            for guard in proj.exact_type_guards:
                if guard.type_reference_parts:
                    names.add(guard.type_reference_parts[-1])
    return frozenset(names)


def identity_discriminated_predicate(
    modules: Iterable[ParsedModule],
) -> Callable[[str], bool]:
    """Check whether a class simple name appears in isinstance/issubclass/match/type guards."""

    module_tuple = tuple(modules)
    discriminated_names: frozenset[str] | None = None

    def _is_discriminated(name: str) -> bool:
        nonlocal discriminated_names
        if discriminated_names is None:
            discriminated_names = _identity_discriminated_names_for_modules(
                module_tuple
            )
        return name in discriminated_names

    return _is_discriminated


def _is_hoistable_mixin(indexed: CompactIndexedClass) -> bool:
    if "." in indexed.qualname or indexed.simple_name.startswith("_"):
        return False
    if indexed.enum_declaration.identity_reasons:
        return False
    if indexed.dataclass_declaration.generates_construction:
        return False
    return (
        not indexed.is_abstract
        and not indexed.abstract_method_names
        and not indexed.is_registration_authority
    )


def _is_pure_constant_mixin_shape(indexed: CompactIndexedClass) -> bool:
    members = _class_member_names(indexed)
    if indexed.resolved_base_symbols or indexed.method_names:
        return False
    return len(members) >= _MIN_PURE_MIXIN_MEMBERS and not (
        members & _LIFECYCLE_MEMBER_NAMES
    )


def _is_non_discriminating_constant_mixin(
    indexed: CompactIndexedClass,
    discriminated_names: frozenset[str],
) -> bool:
    return (
        _is_pure_constant_mixin_shape(indexed)
        and indexed.simple_name not in discriminated_names
    )


def _shares_domain_ancestor(
    class_index: CompactClassFamilyIndex,
    mixin_symbol: str,
    base_symbol: str,
) -> bool:
    """True when `mixin` and `base` share a scanned domain ancestor, indicating
    `mixin` is a sibling/join branch rather than an orthogonal capability mixin."""

    shared = set(class_index.ancestor_symbols(mixin_symbol)) & set(
        class_index.ancestor_symbols(base_symbol)
    )
    return any(sym in class_index.classes_by_symbol for sym in shared)


def _has_lineage_member_conflict(
    class_index: CompactClassFamilyIndex,
    mixin_members: frozenset[str],
    base_symbol: str,
    covered_symbols: frozenset[str],
) -> bool:
    """Return True if hoisting `mixin_members` onto `base_symbol` conflicts with `base_symbol`,
    its ancestors, or any uncovered descendant's full resolved ancestor MRO (Paper 1 Theorem 4.11)."""

    if not mixin_members:
        return False
    classes = class_index.classes_by_symbol
    uncovered_descendants = (
        set(class_index.descendant_symbols(base_symbol)) - covered_symbols
    )
    checked = (
        set(class_index.ancestor_symbols(base_symbol))
        | {base_symbol}
        | uncovered_descendants
    )
    for descendant in uncovered_descendants:
        checked.update(class_index.ancestor_symbols(descendant))
    for symbol in checked:
        cls = classes.get(symbol)
        if cls is not None and (mixin_members & _class_member_names(cls)):
            return True
    return False


@dataclass(frozen=True)
class RepeatedLeafMixinCandidate:
    """One mixin repeated across subclasses of one shared owning base."""

    mixin: CompactIndexedClass
    base: CompactIndexedClass
    covered_subclasses: tuple[CompactIndexedClass, ...]
    total_direct_subclasses: int
    all_subclasses_covered: bool
    cross_family_count: int

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (
            SourceLocation(self.base.file_path, self.base.line, self.base.qualname),
            SourceLocation(self.mixin.file_path, self.mixin.line, self.mixin.qualname),
            *(
                SourceLocation(sub.file_path, sub.line, sub.qualname)
                for sub in self.covered_subclasses
            ),
        )

    def summary(self) -> str:
        leaves = ", ".join(f"`{sub.qualname}`" for sub in self.covered_subclasses[:4])
        extra = (
            f" (+{len(self.covered_subclasses) - 4} more)"
            if len(self.covered_subclasses) > 4
            else ""
        )
        scope = (
            f"all {len(self.covered_subclasses)}/{self.total_direct_subclasses}"
            if self.all_subclasses_covered
            else f"{len(self.covered_subclasses)}/{self.total_direct_subclasses}"
        )
        cross = (
            f" (attached across {self.cross_family_count} base families)"
            if self.cross_family_count >= 2
            else ""
        )
        return (
            f"{scope} subclass(es) of `{self.base.qualname}` ({leaves}{extra}) manually "
            f"repeat mixin `{self.mixin.qualname}`{cross}; hoist `{self.mixin.qualname}` "
            f"onto `{self.base.qualname}` and remove it from the covered leaves."
        )

    def metrics(self) -> MappingMetrics:
        return MappingMetrics.from_field_names(
            mapping_site_count=len(self.covered_subclasses),
            mapping_name=self.mixin.simple_name,
            field_names=tuple(sub.simple_name for sub in self.covered_subclasses),
        )


def _deduplicate_co_inherited_bases(
    class_index: CompactClassFamilyIndex,
    entries: list[tuple[str, tuple[str, ...], bool]],
) -> list[tuple[str, tuple[str, ...], bool]]:
    """Keep the owning base when two candidate bases cover the exact same or subset of leaves."""

    classes = class_index.classes_by_symbol
    children = class_index.children_by_symbol

    def _base_priority(
        base_symbol: str, covered: tuple[str, ...], all_cov: bool
    ) -> tuple[int, int, int, int, str]:
        base_cls = classes[base_symbol]
        return (
            len(covered),
            1 if (base_cls.is_abstract or base_cls.is_registration_authority) else 0,
            len(children.get(base_symbol, ())),
            1 if all_cov else 0,
            base_symbol,
        )

    ordered = sorted(
        entries,
        key=lambda item: _base_priority(item[0], item[1], item[2]),
        reverse=True,
    )
    kept: list[tuple[str, tuple[str, ...], bool]] = []
    covered_so_far: set[str] = set()
    for base_sym, covered, all_cov in ordered:
        covered_set = set(covered)
        if covered_set.issubset(covered_so_far):
            continue
        kept.append((base_sym, covered, all_cov))
        covered_so_far.update(covered_set)
    return kept


def repeated_leaf_mixin_candidates(
    class_index: CompactClassFamilyIndex,
    projections: Iterable[CompactModuleClassProjection] = (),
    *,
    includes_path: Callable[[Path], bool] | None = None,
    target_paths: frozenset[str] | None = None,
    is_discriminated: Callable[[str], bool] | None = None,
) -> tuple[RepeatedLeafMixinCandidate, ...]:
    """Collect all sound repeated-leaf-mixin hoisting candidates (Signals B1 and B2)."""

    classes = class_index.classes_by_symbol
    discriminated = (
        frozenset()
        if is_discriminated is not None
        else _identity_discriminated_names(projections)
    )
    results: list[RepeatedLeafMixinCandidate] = []
    path_hits: dict[str, bool] = {}

    def _in_scope(file_path: str) -> bool:
        if target_paths is not None:
            return file_path in target_paths
        if includes_path is None:
            return True
        cached = path_hits.get(file_path)
        if cached is None:
            cached = includes_path(Path(file_path))
            path_hits[file_path] = cached
        return cached

    scoped = target_paths is not None or includes_path is not None
    for mixin_sym, mixin_cls in sorted(classes.items()):
        if not _is_hoistable_mixin(mixin_cls):
            continue
        direct_subs = tuple(
            sub for sub in class_index.children_by_symbol.get(mixin_sym, ()) if sub in classes
        )
        if len(direct_subs) < 2:
            continue
        mixin_members = _mixin_lineage_member_names(class_index, mixin_sym)
        mixin_ancestors = frozenset(class_index.ancestor_symbols(mixin_sym))

        by_base: dict[str, list[str]] = defaultdict(list)
        for sub_sym in direct_subs:
            for base_sym in classes[sub_sym].resolved_base_symbols:
                if base_sym == mixin_sym or base_sym not in classes:
                    continue
                if (
                    mixin_sym in class_index.ancestor_symbols(base_sym)
                    or base_sym in mixin_ancestors
                ):
                    continue
                by_base[base_sym].append(sub_sym)
        if not by_base:
            continue
        if scoped and not (
            _in_scope(mixin_cls.file_path)
            or any(_in_scope(classes[base_sym].file_path) for base_sym in by_base)
            or any(
                _in_scope(classes[sub_sym].file_path)
                for subs in by_base.values()
                for sub_sym in subs
            )
        ):
            continue
        is_pure_const = _is_pure_constant_mixin_shape(mixin_cls) and not (
            is_discriminated(mixin_cls.simple_name)
            if is_discriminated is not None
            else mixin_cls.simple_name in discriminated
        )

        b1_entries: list[tuple[str, tuple[str, ...], bool]] = []
        single_leaf_entries: list[tuple[str, tuple[str, ...], bool]] = []
        for base_sym, covered_list in sorted(by_base.items()):
            base_cls = classes[base_sym]
            if "." in base_cls.qualname or base_cls.simple_name.startswith("_"):
                continue
            if PythonSourcePathPolicy.crosses_test_to_production_boundary(
                mixin_cls.file_path, base_cls.file_path
            ):
                continue
            covered = tuple(sorted(dict.fromkeys(covered_list)))
            if all(
                PythonSourcePathPolicy.crosses_test_to_production_boundary(
                    classes[sub].file_path, base_cls.file_path
                )
                for sub in covered
            ):
                continue
            base_children = tuple(
                child
                for child in class_index.children_by_symbol.get(base_sym, ())
                if child in classes
            )
            if len(base_children) < 2:
                continue
            all_covered = len(covered) >= 2 and set(base_children).issubset(set(covered))
            if not all_covered and not is_pure_const:
                continue
            if _shares_domain_ancestor(class_index, mixin_sym, base_sym):
                continue
            if _has_lineage_member_conflict(
                class_index, mixin_members, base_sym, frozenset(covered)
            ):
                continue
            covered_set = frozenset(covered)
            if not (
                _detector_hoist_mro_is_sound(
                    class_index, base_sym, mixin_sym, covered_set, prepend=True
                )
                or _detector_hoist_mro_is_sound(
                    class_index, base_sym, mixin_sym, covered_set, prepend=False
                )
            ):
                continue
            if all_covered:
                b1_entries.append((base_sym, covered, True))
            elif is_pure_const and len(covered) >= 2:
                b1_entries.append((base_sym, covered, False))
            elif is_pure_const and len(covered) == 1:
                single_leaf_entries.append((base_sym, covered, False))

        kept_b1 = _deduplicate_co_inherited_bases(class_index, b1_entries)
        kept_all = list(kept_b1)
        if is_pure_const and kept_b1 and single_leaf_entries:
            covered_leaves = {leaf for _, cov, _ in kept_b1 for leaf in cov}
            uncovered_singles = [
                entry
                for entry in single_leaf_entries
                if not set(entry[1]).issubset(covered_leaves)
            ]
            if uncovered_singles:
                kept_all.extend(
                    _deduplicate_co_inherited_bases(class_index, uncovered_singles)
                )

        cross_family_count = len(kept_all)
        for base_sym, covered, all_cov in kept_all:
            base_cls = classes[base_sym]
            if scoped and not (
                _in_scope(mixin_cls.file_path)
                or _in_scope(base_cls.file_path)
                or any(_in_scope(classes[sub].file_path) for sub in covered)
            ):
                continue
            total_children = len(
                tuple(
                    child
                    for child in class_index.children_by_symbol.get(base_sym, ())
                    if child in classes
                )
            )
            results.append(
                RepeatedLeafMixinCandidate(
                    mixin=mixin_cls,
                    base=base_cls,
                    covered_subclasses=tuple(classes[sub] for sub in covered),
                    total_direct_subclasses=total_children,
                    all_subclasses_covered=all_cov,
                    cross_family_count=cross_family_count,
                )
            )

    return tuple(
        sorted(
            results,
            key=lambda item: (
                item.base.file_path,
                item.base.line,
                item.base.qualname,
                item.mixin.qualname,
            ),
        )
    )


def _assigned_names(target: ast.expr) -> tuple[str, ...]:
    match target:
        case ast.Name(id=name):
            return (name,)
        case ast.Tuple(elts=elts) | ast.List(elts=elts):
            return tuple(name for elt in elts for name in _assigned_names(elt))
        case ast.Starred(value=value):
            return _assigned_names(value)
        case _:
            return ()


def _top_level_bound_names(stmt: ast.stmt) -> tuple[str, ...]:
    match stmt:
        case ast.ClassDef(name=name) | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
            return (name,)
        case ast.Assign(targets=targets):
            return tuple(name for target in targets for name in _assigned_names(target))
        case ast.AnnAssign(target=ast.Name(id=name)):
            return (name,)
        case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
            return tuple(
                alias.asname or alias.name.split(".", 1)[0] for alias in aliases
            )
        case _:
            return ()


def _statement_block_span(
    body: list[ast.stmt],
    index: int,
    lines: list[str],
) -> tuple[int, int]:
    """1-based inclusive `(start_line, end_line)` including decorators and attached comments."""

    stmt = body[index]
    match stmt:
        case ast.stmt(end_lineno=int() as end_line):
            pass
        case _:
            raise NeedsInput(
                f"statement at line {stmt.lineno} lacks an end line number",
                NeededInput.OPERATION,
            )
    start = statement_start_line(stmt)
    floor = 1
    if index > 0:
        match body[index - 1]:
            case ast.stmt(end_lineno=int() as prev_end):
                floor = prev_end + 1
    while start > floor and lines[start - 2].lstrip().startswith("#"):
        start -= 1
    return start, end_line


def _has_registration_order_sensitivity(
    class_index: CompactClassFamilyIndex,
    indexed: CompactIndexedClass,
) -> bool:
    if indexed.is_registration_authority:
        return True
    for anc_sym in class_index.ancestor_symbols(indexed.symbol):
        anc = class_index.classes_by_symbol.get(anc_sym)
        if anc is None:
            continue
        if anc.is_registration_authority or "__init_subclass__" in _class_member_names(anc):
            return True
    return False


def _reordered_source_moving_mixin_above_base(
    snapshot: CodemodSourceSnapshot,
    base: OverlapClass,
    mixin: OverlapClass,
) -> str:
    """Move `mixin` (and its closed transitive pure-class dependency closure declared
    between `base` and `mixin`) immediately above `base` in the same module."""

    parsed_module = snapshot.parsed_module_for_source_path(base.file_path)
    body = parsed_module.module.body
    base_idx = next(
        (
            idx
            for idx, stmt in enumerate(body)
            if isinstance(stmt, ast.ClassDef)
            and stmt.name == base.node.name
            and stmt.lineno == base.node.lineno
        ),
        None,
    )
    mixin_idx = next(
        (
            idx
            for idx, stmt in enumerate(body)
            if isinstance(stmt, ast.ClassDef)
            and stmt.name == mixin.node.name
            and stmt.lineno == mixin.node.lineno
        ),
        None,
    )
    if base_idx is None or mixin_idx is None or mixin_idx <= base_idx:
        raise NeedsInput(
            f"`{mixin.qualname}` is declared below `{base.qualname}` in `{base.file_path}`",
            NeededInput.SOURCE_CHANGE,
        )

    name_to_idx: dict[str, int] = {}
    for idx in range(base_idx, mixin_idx + 1):
        for bound_name in _top_level_bound_names(body[idx]):
            if bound_name in name_to_idx:
                raise NeedsInput(
                    f"`{bound_name}` is rebound between `{base.qualname}` and "
                    f"`{mixin.qualname}` in `{base.file_path}`",
                    NeededInput.SOURCE_CHANGE,
                )
            name_to_idx[bound_name] = idx

    move_indices: set[int] = {mixin_idx}
    pending = [mixin_idx]
    while pending:
        current_idx = pending.pop()
        stmt = body[current_idx]
        if not isinstance(stmt, ast.ClassDef) or current_idx == base_idx:
            raise NeedsInput(
                f"`{mixin.qualname}` depends on `{base.qualname}` or a non-class "
                f"declaration in `{base.file_path}`",
                NeededInput.SOURCE_CHANGE,
            )
        for node in ast.walk(stmt):
            if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)):
                continue
            dep_idx = name_to_idx.get(node.id)
            if dep_idx is None or dep_idx >= mixin_idx or dep_idx in move_indices:
                continue
            if dep_idx == base_idx or not isinstance(body[dep_idx], ast.ClassDef):
                raise NeedsInput(
                    f"`{mixin.qualname}` depends on `{node.id}` declared at or after "
                    f"`{base.qualname}` in `{base.file_path}`",
                    NeededInput.SOURCE_CHANGE,
                )
            move_indices.add(dep_idx)
            pending.append(dep_idx)

    index = snapshot.overlap_class_index
    module_name = base.facts.module_name
    skipped_ancestors: set[str] = set()
    for idx in range(base_idx, mixin_idx):
        if idx in move_indices:
            continue
        skipped_stmt = body[idx]
        if isinstance(skipped_stmt, ast.ClassDef):
            skipped_sym = f"{module_name}.{skipped_stmt.name}"
            if skipped_sym in index.classes_by_symbol:
                skipped_ancestors.add(skipped_sym)
                skipped_ancestors.update(index.ancestor_symbols(skipped_sym))

    ordered_moves = sorted(move_indices)
    for idx in ordered_moves:
        moved_stmt = body[idx]
        if not isinstance(moved_stmt, ast.ClassDef):
            raise NeedsInput(
                f"cannot reorder non-class statement at line {moved_stmt.lineno}",
                NeededInput.SOURCE_CHANGE,
            )
        moved_cls = index.classes_by_symbol.get(f"{module_name}.{moved_stmt.name}")
        if moved_cls is None:
            raise NeedsInput(
                f"moved class `{moved_stmt.name}` is not indexed in `{base.file_path}`",
                NeededInput.SOURCE_CHANGE,
            )
        if _has_registration_order_sensitivity(index, moved_cls):
            moved_ancestors = {moved_cls.symbol, *index.ancestor_symbols(moved_cls.symbol)}
            if any(sym in index.classes_by_symbol for sym in moved_ancestors & skipped_ancestors):
                raise NeedsInput(
                    f"reordering `{moved_cls.qualname}` above `{base.qualname}` could change "
                    f"registration order in `{base.file_path}`",
                    NeededInput.SOURCE_CHANGE,
                )

    source = snapshot.sources_by_file_path[base.file_path]
    lines = source.splitlines(keepends=True)
    base_start, _ = _statement_block_span(body, base_idx, lines)
    move_spans = tuple(_statement_block_span(body, idx, lines) for idx in ordered_moves)

    moved_blocks: list[str] = []
    removed_line_indices: set[int] = set()
    for start_line, end_line in move_spans:
        block = "".join(lines[start_line - 1 : end_line]).rstrip("\n") + "\n"
        moved_blocks.append(block)
        for line_idx in range(start_line - 1, end_line):
            removed_line_indices.add(line_idx)
        # Drop up to two immediately preceding blank lines that only separated this block.
        blanks_before = 0
        cursor = start_line - 2
        while cursor >= 0 and lines[cursor].strip() == "" and blanks_before < 2:
            if cursor < base_start - 1:
                break
            removed_line_indices.add(cursor)
            blanks_before += 1
            cursor -= 1

    insertion_prefix = "\n\n\n".join(block.rstrip("\n") for block in moved_blocks) + "\n\n\n"
    rebuilt: list[str] = []
    for line_idx, line in enumerate(lines):
        if line_idx == base_start - 1:
            rebuilt.append(insertion_prefix)
        if line_idx in removed_line_indices:
            continue
        rebuilt.append(line)
    reordered_source = "".join(rebuilt)
    try:
        ast.parse(reordered_source)
    except SyntaxError as error:
        raise NeedsInput(
            f"reordering `{mixin.qualname}` above `{base.qualname}` produced invalid syntax: {error}",
            NeededInput.OPERATION,
        ) from error
    return reordered_source


def _hoist_mro_breakage(
    snapshot: CodemodSourceSnapshot,
    base: OverlapClass,
    mixin: OverlapClass,
    covered: tuple[OverlapClass, ...],
    *,
    prepend: bool,
) -> str | None:
    """The first class for which, by Python's real C3 algorithm, hoisting `mixin` onto
    `base` and dropping it from `covered` leaves no valid MRO, changes a member lookup
    winner, lets an opaque external base jump ahead of `mixin`, or reorders `super()`;
    None when every class under `base` keeps all of them."""

    c3 = snapshot.class_overlap_verdicts
    index = snapshot.overlap_class_index
    classes = index.classes_by_symbol
    covered_symbols = frozenset(leaf.symbol for leaf in covered)
    affected = tuple(
        sym
        for sym in (base.symbol, *index.descendant_symbols(base.symbol))
        if sym in classes
    )
    affected_set = frozenset(affected)
    built: dict[str, type] = {}
    broken: list[str] = []

    def _resolve_inert(sym: str) -> type:
        if sym in built:
            return built[sym]
        if sym not in affected_set:
            return c3.inert(sym)
        current_bases = c3.bases(sym)
        if sym == base.symbol:
            new_bases = (
                (mixin.symbol, *current_bases)
                if prepend
                else (*current_bases, mixin.symbol)
            )
        elif sym in covered_symbols:
            new_bases = tuple(b for b in current_bases if b != mixin.symbol) or (
                NativeMroBase.OBJECT.value,
            )
        else:
            new_bases = current_bases
        try:
            inert_cls = DeclarationMroType.from_declaration(
                c3.declared(sym),
                tuple(_resolve_inert(b) for b in new_bases),
            )
        except (TypeError, NeedsInput):
            broken.append(sym)
            raise NeedsInput(
                f"hoisting `{mixin.qualname}` onto `{base.qualname}` breaks C3 MRO for `{sym}`",
                NeededInput.SOURCE_CHANGE,
            )
        built[sym] = inert_cls
        return inert_cls

    try:
        before_mros = {
            sym: tuple(DeclaredC3.entry_symbol(entry) for entry in c3.inert(sym).__mro__)
            for sym in affected
        }
        for sym in affected:
            _resolve_inert(sym)
    except NeedsInput:
        return broken[0] if broken else base.symbol

    after_mros = {
        sym: tuple(DeclaredC3.entry_symbol(entry) for entry in built[sym].__mro__)
        for sym in affected
    }
    return _first_changed_lookup(
        index,
        affected,
        before_mros,
        after_mros,
        mixin_symbol=mixin.symbol,
        covered_symbols=covered_symbols,
        snapshot=snapshot,
    )


@dataclass(frozen=True)
class RepeatedLeafMixinHoistProof:
    """Proved hoist of `mixin` onto `base`, dropping `mixin` from `covered` leaves."""

    base: OverlapClass
    mixin: OverlapClass
    covered: tuple[tuple[OverlapClass, ast.expr], ...]
    prepend_base: bool
    import_source: str | None

    def all_edits(
        self,
        snapshot: CodemodSourceSnapshot,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        edits: list[NominalSourceEdit] = []
        if self.import_source is not None:
            edits.append(
                ModuleImportMutation.from_source(
                    file_path=self.base.file_path,
                    import_source=self.import_source,
                    rationale=rationale,
                )
            )
        base_header = ClassHeaderSpanSourceAuthority(
            self.base.node,
            snapshot.sources_by_file_path[self.base.file_path],
        )
        base_name = self.mixin.facts.simple_name
        updated_base_lines = (
            base_header.with_prepended_base(base_name)
            if self.prepend_base
            else base_header.with_added_base(base_name)
        )
        edits.extend(
            base_header.source_edits(
                updated_base_lines,
                file_path=self.base.file_path,
                rationale=rationale,
            )
        )

        dropped_by_file: dict[str, list[ast.expr]] = defaultdict(list)
        for leaf, dropped_base in self.covered:
            leaf_header = ClassHeaderSpanSourceAuthority(
                leaf.node,
                snapshot.sources_by_file_path[leaf.file_path],
            )
            kept_items = tuple(
                leaf_header.item_source_in(leaf_header.source, base_node)
                for base_node in leaf.node.bases
                if base_node is not dropped_base
            )
            edits.extend(
                leaf_header.source_edits(
                    leaf_header.with_base_items(kept_items),
                    file_path=leaf.file_path,
                    rationale=rationale,
                )
            )
            dropped_by_file[leaf.file_path].append(dropped_base)

        for leaf_file_path, dropped_nodes in sorted(dropped_by_file.items()):
            retained = (
                frozenset((base_name,))
                if leaf_file_path == self.base.file_path
                else frozenset()
            )
            edits.extend(
                obsolete_import_edits(
                    snapshot,
                    leaf_file_path,
                    tuple(dropped_nodes),
                    rationale,
                    retained_names=retained,
                )
            )
        return tuple(edits)

    @classmethod
    def require_uncovered_members_kept(
        cls,
        index: CompactClassFamilyIndex,
        base: OverlapClass,
        mixin: OverlapClass,
        covered_symbols: frozenset[str],
    ) -> None:
        """Refuse when `base`, an ancestor, or an uncovered descendant declares a member
        the mixin also declares: the leaves repeat the mixin, every other member of the
        family is assumed to keep its members untouched (Paper 1 Theorem 4.11)."""

        if _has_lineage_member_conflict(
            index,
            _mixin_lineage_member_names(index, mixin.symbol),
            base.symbol,
            covered_symbols,
        ):
            raise NeedsInput(
                f"hoisting `{mixin.qualname}` onto `{base.qualname}` overrides a member "
                "inherited by an uncovered descendant (Paper 1 Theorem 4.11)",
                NeededInput.SOURCE_CHANGE,
            )

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        base_target: SourceRewriteTarget,
        mixin_target: SourceRewriteTarget,
        covered_targets: tuple[SourceRewriteTarget, ...],
    ) -> RepeatedLeafMixinHoistProof:
        base = OverlapClass.require(snapshot, base_target)
        mixin = OverlapClass.require(snapshot, mixin_target)
        if base.symbol == mixin.symbol:
            raise NeedsInput(
                f"`{mixin.qualname}` cannot be hoisted onto itself",
                NeededInput.SOURCE_CHANGE,
            )
        if PythonSourcePathPolicy.crosses_test_to_production_boundary(
            mixin.file_path, base.file_path
        ):
            raise NeedsInput(
                f"test-module mixin `{mixin.qualname}` cannot be hoisted onto production "
                f"base `{base.qualname}`",
                NeededInput.SOURCE_CHANGE,
            )
        index = snapshot.overlap_class_index
        if mixin.symbol in index.ancestor_symbols(base.symbol):
            raise NeedsInput(
                f"`{base.qualname}` already inherits `{mixin.qualname}`",
                NeededInput.SOURCE_CHANGE,
            )
        if base.symbol in index.ancestor_symbols(mixin.symbol):
            raise NeedsInput(
                f"`{mixin.qualname}` already inherits `{base.qualname}`",
                NeededInput.SOURCE_CHANGE,
            )
        if _shares_domain_ancestor(index, mixin.symbol, base.symbol):
            raise NeedsInput(
                f"`{mixin.qualname}` and `{base.qualname}` share a scanned domain ancestor "
                "(Paper 1 Proposition 4.2)",
                NeededInput.SOURCE_CHANGE,
            )
        if not covered_targets:
            raise NeedsInput(
                f"hoisting `{mixin.qualname}` onto `{base.qualname}` requires covered subclasses",
                NeededInput.SOURCE_CHANGE,
            )
        base_header = ClassHeaderSpanSourceAuthority(
            base.node, snapshot.sources_by_file_path[base.file_path]
        )
        if not base_header.can_rewrite:
            raise NeedsInput(
                f"`{base.qualname}` has an unrewritable class header",
                NeededInput.OPERATION,
            )
        if mixin.file_path == base.file_path and mixin.node.lineno >= base.node.lineno:
            raise NeedsInput(
                f"`{mixin.qualname}` is declared below `{base.qualname}` in `{base.file_path}`",
                NeededInput.SOURCE_CHANGE,
            )
        if mixin.file_path != base.file_path and snapshot.module_import_graph.import_would_create_cycle(
            importing_file_path=base.file_path,
            imported_file_path=mixin.file_path,
        ):
            raise NeedsInput(
                f"hoisting `{mixin.qualname}` onto `{base.qualname}` closes an import cycle "
                f"between `{base.facts.module_name}` and `{mixin.facts.module_name}`",
                NeededInput.SOURCE_CHANGE,
            )

        covered_entries: list[tuple[OverlapClass, ast.expr]] = []
        covered_overlaps: list[OverlapClass] = []
        verdicts = snapshot.class_overlap_verdicts
        for target in covered_targets:
            leaf = OverlapClass.require(snapshot, target)
            if base.symbol not in index.ancestor_symbols(leaf.symbol):
                raise NeedsInput(
                    f"`{leaf.qualname}` does not inherit `{base.qualname}`",
                    NeededInput.SOURCE_CHANGE,
                )
            referenced = tuple(referenced_bases(leaf.node))
            if len(referenced) != len(leaf.node.bases):
                raise NeedsInput(
                    f"`{leaf.qualname}` has a computed base",
                    NeededInput.SOURCE_CHANGE,
                )
            listed = verdicts.bases(leaf.symbol)
            matching_indices = tuple(
                idx
                for idx, sym in enumerate(listed[: len(referenced)])
                if sym == mixin.symbol and _is_plain_base_expression(referenced[idx][0])
            )
            if len(matching_indices) != 1:
                raise NeedsInput(
                    f"`{leaf.qualname}` does not list `{mixin.qualname}` as one direct plain base",
                    NeededInput.SOURCE_CHANGE,
                )
            leaf_header = ClassHeaderSpanSourceAuthority(
                leaf.node, snapshot.sources_by_file_path[leaf.file_path]
            )
            if not leaf_header.can_rewrite:
                raise NeedsInput(
                    f"`{leaf.qualname}` has an unrewritable class header",
                    NeededInput.OPERATION,
                )
            ancestry = require_static_c3(snapshot, leaf.facts)
            creation = ClassCreationProof.dropping(
                snapshot, leaf.facts, ancestry, (mixin.symbol,)
            )
            creation.require_unchanged()
            BasesReaders(snapshot).require_unread(
                leaf.facts, (mixin.symbol,), creation.installed_packages()
            )
            covered_overlaps.append(leaf)
            covered_entries.append((leaf, referenced[matching_indices[0]][0]))

        if all(
            PythonSourcePathPolicy.crosses_test_to_production_boundary(
                leaf.file_path, base.file_path
            )
            for leaf in covered_overlaps
        ):
            raise NeedsInput(
                f"test-module subclasses cannot hoist `{mixin.qualname}` onto production base "
                f"`{base.qualname}`",
                NeededInput.SOURCE_CHANGE,
            )

        covered_tuple = tuple(covered_overlaps)
        cls.require_uncovered_members_kept(
            index, base, mixin, frozenset(leaf.symbol for leaf in covered_tuple)
        )
        prepended_breakage = _hoist_mro_breakage(
            snapshot, base, mixin, covered_tuple, prepend=True
        )
        prepend_base = prepended_breakage is None
        appended_breakage = (
            None
            if prepend_base
            else _hoist_mro_breakage(snapshot, base, mixin, covered_tuple, prepend=False)
        )
        if prepended_breakage is not None and appended_breakage is not None:
            broken = " and ".join(
                f"`{broken_class.qualname}` ({broken_class.file_path}:{broken_class.line}) "
                f"with `{mixin.facts.simple_name}` {position}"
                for position, broken_class in (
                    ("first", index.classes_by_symbol[prepended_breakage]),
                    ("last", index.classes_by_symbol[appended_breakage]),
                )
            )
            raise NeedsInput(
                f"hoisting `{mixin.qualname}` onto `{base.qualname}` breaks C3 MRO or "
                f"changes an inherited member lookup of {broken}; a class whose lookup "
                f"changes must not get `{mixin.facts.simple_name}` (Paper 1 Theorem 4.17)",
                NeededInput.SOURCE_CHANGE,
            )

        mixin_digest = snapshot.source_index.targets_matching_repository_symbol(mixin.symbol)
        if len(mixin_digest) != 1:
            raise NeedsInput(
                f"`{mixin.symbol}` does not resolve to one class target",
                NeededInput.PROOF,
            )
        ref_proof = ClassAuthorityReferenceProof.from_context(
            snapshot,
            ResolvedClassTarget.from_digest(mixin_digest[0], mixin.node),
            base.file_path,
        )
        try:
            import_source = ref_proof.required_import_source(snapshot)
        except ValueError as error:
            raise NeedsInput(str(error), NeededInput.SOURCE_CHANGE) from error

        return cls(
            base=base,
            mixin=mixin,
            covered=tuple(covered_entries),
            prepend_base=prepend_base,
            import_source=import_source,
        )


@dataclass(frozen=True, kw_only=True)
class HoistRepeatedLeafMixinOperation(RepositorySourceReprovedOperation):
    """Hoist one repeated leaf mixin onto its owning base, drop it from covered leaves,
    and prune obsolete leaf-module imports (relocating the mixin down first when an
    import cycle would otherwise form)."""

    proof_type: ClassVar[type[RepeatedLeafMixinHoistProof]] = RepeatedLeafMixinHoistProof
    mixin_target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    covered_targets: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget)
    )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        base = OverlapClass.require(snapshot, self.target)
        mixin = OverlapClass.require(snapshot, self.mixin_target)
        if (
            mixin.file_path != base.file_path
            and snapshot.module_import_graph.import_would_create_cycle(
                importing_file_path=base.file_path,
                imported_file_path=mixin.file_path,
            )
        ):
            rationale = self.rationale_text(
                f"Move `{mixin.qualname}` down to `{base.facts.module_name}`, hoist it "
                f"onto `{base.qualname}`, and drop redundant leaf inheritance."
            )
            move_op = RelocateSymbolsToModuleOperation(
                target=SourceRewriteTarget(file_path=mixin.file_path),
                symbol_qualnames=(mixin.qualname,),
                destination_path=base.file_path,
                rationale=rationale,
            )
            hoist_after_move = replace(
                self,
                mixin_target=SourceRewriteTarget(
                    file_path=base.file_path,
                    qualname=mixin.qualname,
                ),
                rationale=rationale,
            )
            return in_order_edits(
                snapshot,
                (move_op, hoist_after_move),
                "hoist_repeated_leaf_mixin",
                rationale,
            )
        if mixin.file_path == base.file_path and mixin.node.lineno >= base.node.lineno:
            rationale = self.rationale_text(
                f"Move `{mixin.qualname}` above `{base.qualname}`, hoist it onto "
                f"`{base.qualname}`, and drop redundant leaf inheritance."
            )
            reordered_source = _reordered_source_moving_mixin_above_base(
                snapshot,
                base,
                mixin,
            )
            reordered_snapshot = snapshot.with_virtual_sources(
                {base.file_path: reordered_source}
            )
            covered_overlaps = tuple(
                OverlapClass.require(snapshot, target)
                for target in self.covered_targets
            )
            hoist_after_reorder = replace(
                self,
                target=SourceRewriteTarget(
                    file_path=base.file_path,
                    qualname=base.qualname,
                ),
                mixin_target=SourceRewriteTarget(
                    file_path=mixin.file_path,
                    qualname=mixin.qualname,
                ),
                covered_targets=tuple(
                    SourceRewriteTarget(
                        file_path=leaf.file_path,
                        qualname=leaf.qualname,
                    )
                    for leaf in covered_overlaps
                ),
                rationale=rationale,
            )
            recipe = RefactorRecipe(
                recipe_id="hoist_repeated_leaf_mixin"
            ).with_operation(hoist_after_reorder)
            sim = recipe.simulate(reordered_snapshot)
            sim.preflight_report.require_clean()
            step_edits = reordered_snapshot.edit_batch_for_recipes((recipe,)).edits
            final_base_source = sim.simulation.rewritten_sources.get(
                base.file_path, reordered_source
            )
            orig_base_source = snapshot.sources_by_file_path[base.file_path]
            edits: list[NominalSourceEdit] = list(
                _line_difference_edits(
                    base.file_path, orig_base_source, final_base_source, rationale
                )
            )
            for edit in step_edits:
                if base.file_path not in edit.affected_file_paths:
                    edits.append(edit)
            return tuple(edits)

        proof = self.proof_type.proved(
            snapshot,
            self.target,
            self.mixin_target,
            self.covered_targets,
        )
        rationale = self.rationale_text(
            f"Hoist `{proof.mixin.qualname}` onto `{proof.base.qualname}` and drop "
            f"redundant leaf inheritance from {len(proof.covered)} subclass(es)."
        )
        return proof.all_edits(snapshot, rationale)


class RepeatedLeafMixinFindingRecipeSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    RepeatedLeafMixinConcept,
):
    """Synthesize a direct hoist or cycle-breaking relocate + hoist recipe."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "hoisting a repeated leaf mixin requires source context",
                (NeededInput.PROOF,),
            )
        return self._evaluate_hoist(finding, finding.evidence, context)

    def _evaluate_hoist(
        self,
        finding: RefactorFinding,
        evidence_items: tuple[SourceLocation, ...],
        context: CodemodSelectorContext,
    ) -> FindingRecipeEvaluation:
        if len(evidence_items) < 2:
            return self.rejected_evaluation(
                "hoisting a repeated leaf mixin requires base and mixin evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        index = snapshot.overlap_class_index
        base_ev = evidence_items[0]
        mixin_ev = evidence_items[1]
        base_sym = index.symbol_for(file_path=base_ev.file_path, qualname=base_ev.symbol)
        mixin_sym = index.symbol_for(file_path=mixin_ev.file_path, qualname=mixin_ev.symbol)
        if base_sym is None or mixin_sym is None:
            return self.rejected_evaluation(
                f"`{base_ev.symbol}` or `{mixin_ev.symbol}` left the source",
                (NeededInput.PROOF,),
            )
        base_cls = index.classes_by_symbol[base_sym]
        mixin_cls = index.classes_by_symbol[mixin_sym]
        covered_targets = tuple(
            source_rewrite_target(index.classes_by_symbol[sym])
            for ev in evidence_items[2:]
            if (sym := index.symbol_for(file_path=ev.file_path, qualname=ev.symbol))
            is not None
        )
        if not covered_targets:
            return self.rejected_evaluation(
                f"no covered leaf subclasses remain for `{mixin_cls.qualname}` under `{base_cls.qualname}`",
                (NeededInput.PROOF,),
            )
        operation = HoistRepeatedLeafMixinOperation(
            target=source_rewrite_target(base_cls),
            mixin_target=source_rewrite_target(mixin_cls),
            covered_targets=covered_targets,
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=(
                    f"Hoist `{mixin_cls.qualname}` onto `{base_cls.qualname}` so covered leaves "
                    "inherit it once from their shared base."
                ),
            ).with_proved_operation(operation, context)
        except (NeedsInput, ValueError) as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "HoistRepeatedLeafMixinOperation",
    "RepeatedLeafMixinCandidate",
    "RepeatedLeafMixinFindingRecipeSynthesizer",
    "RepeatedLeafMixinHoistProof",
    "identity_discriminated_predicate",
    "repeated_leaf_mixin_candidates",
)
