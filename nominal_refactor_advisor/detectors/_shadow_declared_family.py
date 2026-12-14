"""Structural meta-invariant detectors preventing low-blast-radius `DeclaredFamily` sandbagging.

Enforces three complementary invariants over a single shared per-module projection:
1. `ShadowDeclaredFamilyDetector` (P138): no re-decoding attributes of already-nominal domain
   objects via `member_named(...)` / `member_or_default(...)`.
2. `LowCardinalityDeclaredFamilyDetector` (P139): minimum real-axis cardinality on keyed/lookup
   `DeclaredFamily` tables (kills 1-leaf disguised `if` branches and 1-2 leaf + `NullMember`
   side-tables mirroring another `DeclaredFamily`'s keys).
3. `InvertedNullPolicyFamilyDetector` (P140): no inverted `NullMember` silent opt-out for
   policy/limit/capability lookup families (enforces global-default + explicit-exception polarity
   on the parent hierarchy).
"""

from __future__ import annotations

import ast
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.finding_recipes import (
    SourceDesignLeadRecipeSynthesizer,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_graph import FastSlottedState

_DECLARED_FAMILY_NAME = "DeclaredFamily"
_NULL_MEMBER_NAME = "NullMember"
_LOOKUP_METHODS = frozenset({"member_named", "member_or_default"})
_SOURCE_PREFILTER_TOKENS = (
    _DECLARED_FAMILY_NAME,
    "declared_name",
    _NULL_MEMBER_NAME,
    "member_named",
    "member_or_default",
)
_WRAPPER_ANNOTATION_NAMES = frozenset({"Optional", "type", "Type"})
_WIRE_DISCRIMINATOR_ATTRS = frozenset(
    {
        "action",
        "code",
        "command",
        "event",
        "kind",
        "method",
        "op",
        "raw",
        "tag",
        "type",
        "value",
    }
)
_WIRE_FRAME_NAME_MARKERS = (
    "Envelope",
    "Frame",
    "Header",
    "Message",
    "Notification",
    "Packet",
    "Payload",
    "Protocol",
    "Request",
    "Rpc",
)
_OPEN_EXTENSION_KEYWORDS = frozenset({"open_extension", "extensible"})
_OPEN_EXTENSION_NAME_MARKERS = ("Extension", "Plugin", "Hook")
_POLICY_CAPABILITY_NAME_MARKERS = (
    "Policy",
    "Limit",
    "Capability",
    "Guard",
    "Budget",
    "Quota",
    "Throttle",
    "Constraint",
    "Enforcement",
    "Override",
    "Compaction",
    "Retention",
    "Timeout",
    "Retry",
    "RateLimit",
    "Safety",
    "Permission",
)
_MAX_NARROW_SHADOW_LEAVES = 2


@dataclass(frozen=True, slots=True)
class DeclaredFamilyMemberRecord(FastSlottedState):
    """Per-class `declared_name`, `affix`, `open_extension`, and `NullMember` facts."""

    class_symbol: str
    simple_name: str
    location: SourceLocation
    declared_name: str
    declared_name_is_none: bool
    is_null_member: bool
    affix: str
    is_open_extension: bool


@dataclass(frozen=True, slots=True)
class FamilyLookupSiteRecord(FastSlottedState):
    """A `member_named` / `member_or_default` call targeting a `DeclaredFamily`."""

    location: SourceLocation
    enclosing_class_symbol: str
    function_name: str
    target_family_name: str
    target_is_cls: bool
    method_name: str

    def resolved_root_symbols(
        self,
        roots_by_member: Mapping[str, Sequence[str]],
        family_roots_by_simple_name: Mapping[str, Sequence[CompactIndexedClass]],
    ) -> tuple[str, ...]:
        if self.target_is_cls:
            if not self.enclosing_class_symbol:
                return ()
            return tuple(roots_by_member.get(self.enclosing_class_symbol, ()))
        return tuple(
            root.symbol
            for root in family_roots_by_simple_name.get(self.target_family_name, ())
        )


@dataclass(frozen=True, slots=True)
class NominalMemberLookupRecord(FamilyLookupSiteRecord):
    """A `member_named` / `member_or_default` call fed by an attribute of a typed parameter."""

    param_name: str
    param_type_name: str
    attr_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ShadowDeclaredFamilyModuleProjection(FastSlottedState):
    """Per-module summary of `DeclaredFamily` members, lookups, and nominal re-decodes."""

    file_path: str
    module_name: str
    members: tuple[DeclaredFamilyMemberRecord, ...]
    lookups: tuple[NominalMemberLookupRecord, ...]
    lookup_sites: tuple[FamilyLookupSiteRecord, ...]


@dataclass(frozen=True, slots=True)
class NarrowShadowOverlap:
    """Overlap between a narrow 1-2 leaf `NullMember` side-table and another `DeclaredFamily`."""

    foreign_family: CompactIndexedClass
    overlapping_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DeclaredFamilyMetaAnalysis:
    """Consolidated structural facts for one `DeclaredFamily` root."""

    family_root: CompactIndexedClass
    root_records: tuple[DeclaredFamilyMemberRecord, ...]
    concrete_members: tuple[CompactIndexedClass, ...]
    concrete_leaves: tuple[CompactIndexedClass, ...]
    concrete_named_leaves: tuple[DeclaredFamilyMemberRecord, ...]
    null_members: tuple[DeclaredFamilyMemberRecord, ...]
    nominal_redecodes: tuple[tuple[NominalMemberLookupRecord, CompactIndexedClass], ...]
    lookup_sites: tuple[FamilyLookupSiteRecord, ...]
    foreign_overlaps: tuple[NarrowShadowOverlap, ...]

    @property
    def is_open_extension(self) -> bool:
        if any(rec.is_open_extension for rec in self.root_records):
            return True
        if any(
            marker in self.family_root.simple_name
            for marker in _OPEN_EXTENSION_NAME_MARKERS
        ):
            return True
        return any(
            marker in base
            for base in self.family_root.declared_base_names
            for marker in _OPEN_EXTENSION_NAME_MARKERS
        )

    @property
    def has_sentinel_null_member(self) -> bool:
        return any(member.declared_name_is_none for member in self.null_members)

    @property
    def is_policy_or_capability_family(self) -> bool:
        names = (
            self.family_root.simple_name,
            *(rec.affix for rec in self.root_records if rec.affix),
        )
        return any(
            marker in name
            for name in names
            for marker in _POLICY_CAPABILITY_NAME_MARKERS
        )

    def touches_scope(self, in_scope_paths: frozenset[str]) -> bool:
        candidate_paths = {self.family_root.file_path}
        candidate_paths.update(lookup.location.file_path for lookup, _ in self.nominal_redecodes)
        candidate_paths.update(site.location.file_path for site in self.lookup_sites)
        candidate_paths.update(member.file_path for member in self.concrete_members)
        candidate_paths.update(member.location.file_path for member in self.null_members)
        return bool(candidate_paths & in_scope_paths)


def _extract_string_annotation_name(raw_text: str) -> str:
    raw = raw_text.strip()
    if not raw:
        return ""
    for part in raw.split("|"):
        candidate = part.strip()
        if not candidate or candidate == "None":
            continue
        if "[" in candidate:
            outer, _, inner = candidate.partition("[")
            outer_name = outer.rsplit(".", 1)[-1].strip()
            candidate = (
                inner.rstrip("]").strip()
                if outer_name in _WRAPPER_ANNOTATION_NAMES
                else outer_name
            )
        return candidate.rsplit(".", 1)[-1]
    return ""


def _extract_str_constant(expr: ast.expr) -> str:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    return ""


def _extract_annotated_class_name(annotation: ast.expr) -> str:
    """Return the simple class name from a parameter type annotation, or empty string."""
    str_ann = _extract_str_constant(annotation)
    if str_ann:
        return _extract_string_annotation_name(str_ann)
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        left = _extract_annotated_class_name(annotation.left)
        if left and left != "None":
            return left
        return _extract_annotated_class_name(annotation.right)
    if isinstance(annotation, ast.Subscript):
        outer_name = _extract_annotated_class_name(annotation.value)
        if outer_name in _WRAPPER_ANNOTATION_NAMES:
            return _extract_annotated_class_name(annotation.slice)
        return outer_name
    if isinstance(annotation, ast.Name):
        return "" if annotation.id == "None" else annotation.id
    if isinstance(annotation, ast.Attribute):
        return annotation.attr
    return ""


def _base_simple_name(base: ast.expr) -> str:
    current: ast.expr = base
    if isinstance(current, ast.Subscript):
        current = current.value
    if isinstance(current, ast.Name):
        return current.id
    if isinstance(current, ast.Attribute):
        return current.attr
    return ""


def _is_wire_frame_boundary(param_type_name: str, attr_names: tuple[str, ...]) -> bool:
    """Return True when a lookup decodes a raw wire/RPC discriminator off a protocol frame."""

    if not attr_names or not all(attr in _WIRE_DISCRIMINATOR_ATTRS for attr in attr_names):
        return False
    return any(marker in param_type_name for marker in _WIRE_FRAME_NAME_MARKERS)


def _param_attr_pair(
    expr: ast.expr, params: Mapping[str, str]
) -> tuple[str, str] | None:
    if not isinstance(expr, ast.Attribute):
        return None
    owner = expr.value
    if not isinstance(owner, ast.Name):
        return None
    if owner.id not in params:
        return None
    return (owner.id, expr.attr)


def _lookup_receiver(call: ast.Call) -> tuple[str, bool, str] | None:
    func = call.func
    if not isinstance(func, ast.Attribute):
        return None
    if func.attr not in _LOOKUP_METHODS or not call.args:
        return None
    receiver = func.value
    if isinstance(receiver, ast.Name):
        return (receiver.id, receiver.id == "cls", func.attr)
    if isinstance(receiver, ast.Attribute):
        return (receiver.attr, False, func.attr)
    return None


def _keyword_expr(stmt: ast.ClassDef, keyword_name: str) -> ast.expr | None:
    for kw in stmt.keywords:
        if kw.arg == keyword_name:
            return kw.value
    return None


def _keyword_constant_equals(
    stmt: ast.ClassDef, keyword_name: str, expected: object
) -> bool:
    expr = _keyword_expr(stmt, keyword_name)
    return isinstance(expr, ast.Constant) and expr.value is expected


def _class_header_family_metadata(
    stmt: ast.ClassDef,
) -> tuple[str, bool, str, bool]:
    """Return `(declared_name, declared_name_is_none, affix, is_open_extension)`."""

    decl_expr = _keyword_expr(stmt, "declared_name")
    declared_name = _extract_str_constant(decl_expr) if decl_expr is not None else ""
    declared_name_is_none = _keyword_constant_equals(stmt, "declared_name", None)

    affix_expr = _keyword_expr(stmt, "affix")
    affix = _extract_str_constant(affix_expr) if affix_expr is not None else ""

    is_open_extension = any(
        _keyword_constant_equals(stmt, key, True) for key in _OPEN_EXTENSION_KEYWORDS
    )
    return declared_name, declared_name_is_none, affix, is_open_extension


def _module_has_family_tokens(source: str) -> bool:
    return any(token in source for token in _SOURCE_PREFILTER_TOKENS)


def _collect_var_sources(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    params: Mapping[str, str],
) -> dict[str, list[tuple[str, str]]]:
    var_sources: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                pair = _param_attr_pair(node.value, params)
                if pair is not None:
                    var_sources[target.id].append(pair)
        elif isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            if isinstance(node.iter, (ast.Tuple, ast.List)):
                for elt in node.iter.elts:
                    pair = _param_attr_pair(elt, params)
                    if pair is not None:
                        var_sources[node.target.id].append(pair)
    return var_sources


def _collect_function_lookups(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    file_path: str,
    enclosing_class_symbol: str,
) -> tuple[list[NominalMemberLookupRecord], list[FamilyLookupSiteRecord]]:
    params: dict[str, str] = {}
    all_args = (
        list(func.args.posonlyargs)
        + list(func.args.args)
        + list(func.args.kwonlyargs)
    )
    for arg in all_args:
        if arg.arg in {"self", "cls"}:
            continue
        annotation = arg.annotation
        if annotation:
            type_name = _extract_annotated_class_name(annotation)
            if type_name:
                params[arg.arg] = type_name

    var_sources = _collect_var_sources(func, params) if params else {}
    lookups: list[NominalMemberLookupRecord] = []
    lookup_sites: list[FamilyLookupSiteRecord] = []
    for node in ast.walk(func):
        if not isinstance(node, ast.Call):
            continue
        receiver = _lookup_receiver(node)
        if receiver is None:
            continue
        target_family_name, target_is_cls, method_name = receiver
        if target_is_cls and not enclosing_class_symbol:
            continue

        loc = SourceLocation(file_path, node.lineno, func.name)
        lookup_sites.append(
            FamilyLookupSiteRecord(
                location=loc,
                enclosing_class_symbol=enclosing_class_symbol,
                function_name=func.name,
                target_family_name=target_family_name,
                target_is_cls=target_is_cls,
                method_name=method_name,
            )
        )
        if not params:
            continue

        arg0 = node.args[0]
        pairs: list[tuple[str, str]] = []
        direct_pair = _param_attr_pair(arg0, params)
        if direct_pair is not None:
            pairs.append(direct_pair)
        elif isinstance(arg0, ast.Name) and arg0.id in var_sources:
            pairs.extend(var_sources[arg0.id])
        if not pairs:
            continue

        attrs_by_param: dict[str, list[str]] = defaultdict(list)
        for param_name, attr_name in pairs:
            if attr_name not in attrs_by_param[param_name]:
                attrs_by_param[param_name].append(attr_name)
        for param_name, attrs in attrs_by_param.items():
            lookups.append(
                NominalMemberLookupRecord(
                    location=loc,
                    enclosing_class_symbol=enclosing_class_symbol,
                    function_name=func.name,
                    target_family_name=target_family_name,
                    target_is_cls=target_is_cls,
                    method_name=method_name,
                    param_name=param_name,
                    param_type_name=params[param_name],
                    attr_names=tuple(attrs),
                )
            )
    return lookups, lookup_sites


class ShadowDeclaredFamilyModuleFamily(
    CollectedFamily[ShadowDeclaredFamilyModuleProjection]
):
    """Per-module projection of `DeclaredFamily` members, lookup sites, and nominal re-decodes."""

    item_type = ShadowDeclaredFamilyModuleProjection
    focused_report_local_only = False

    @classmethod
    def collect(
        cls, parsed_module: ParsedModule
    ) -> list[ShadowDeclaredFamilyModuleProjection]:
        if is_test_module_path(parsed_module.file_path):
            return []
        if not _module_has_family_tokens(parsed_module.source):
            return []

        members: list[DeclaredFamilyMemberRecord] = []
        lookups: list[NominalMemberLookupRecord] = []
        lookup_sites: list[FamilyLookupSiteRecord] = []

        def visit_body(
            statements: Sequence[ast.stmt], class_stack: tuple[str, ...]
        ) -> None:
            enclosing_symbol = (
                f"{parsed_module.module_name}.{'.'.join(class_stack)}"
                if class_stack
                else ""
            )
            for stmt in statements:
                if isinstance(stmt, ast.ClassDef):
                    next_stack = (*class_stack, stmt.name)
                    class_symbol = f"{parsed_module.module_name}.{'.'.join(next_stack)}"
                    (
                        declared_name,
                        declared_name_is_none,
                        affix,
                        is_open_extension,
                    ) = _class_header_family_metadata(stmt)
                    base_names = tuple(_base_simple_name(base) for base in stmt.bases)
                    is_null_member = _NULL_MEMBER_NAME in base_names
                    is_family_root = _DECLARED_FAMILY_NAME in base_names
                    has_family_fact = any(
                        (
                            declared_name,
                            declared_name_is_none,
                            is_null_member,
                            is_family_root,
                            affix,
                            is_open_extension,
                        )
                    )
                    if has_family_fact:
                        members.append(
                            DeclaredFamilyMemberRecord(
                                class_symbol=class_symbol,
                                simple_name=stmt.name,
                                location=SourceLocation(
                                    parsed_module.file_path,
                                    stmt.lineno,
                                    stmt.name,
                                ),
                                declared_name=declared_name,
                                declared_name_is_none=declared_name_is_none,
                                is_null_member=is_null_member,
                                affix=affix,
                                is_open_extension=is_open_extension,
                            )
                        )
                    visit_body(stmt.body, next_stack)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fn_lookups, fn_sites = _collect_function_lookups(
                        stmt,
                        file_path=parsed_module.file_path,
                        enclosing_class_symbol=enclosing_symbol,
                    )
                    lookups.extend(fn_lookups)
                    lookup_sites.extend(fn_sites)

        visit_body(parsed_module.module.body, ())
        if not any((members, lookups, lookup_sites)):
            return []
        return [
            ShadowDeclaredFamilyModuleProjection(
                file_path=parsed_module.file_path,
                module_name=parsed_module.module_name,
                members=tuple(members),
                lookups=tuple(lookups),
                lookup_sites=tuple(lookup_sites),
            )
        ]


def _matching_foreign_keys(
    keys: Sequence[str], foreign_keys: frozenset[str]
) -> tuple[str, ...]:
    matched: list[str] = []
    for key in keys:
        if key in foreign_keys:
            matched.append(key)
            continue
        for sep in ("/", ":"):
            if sep in key and key.split(sep, 1)[0] in foreign_keys:
                matched.append(key)
                break
    return tuple(sorted(set(matched)))


def _analyze_declared_families(
    class_index: CompactClassFamilyIndex,
    projections: Sequence[ShadowDeclaredFamilyModuleProjection],
) -> tuple[DeclaredFamilyMetaAnalysis, ...]:
    family_roots: dict[str, CompactIndexedClass] = {}
    family_roots_by_simple_name: dict[str, list[CompactIndexedClass]] = defaultdict(list)
    for symbol, indexed in class_index.classes_by_symbol.items():
        if any(
            base.rsplit(".", 1)[-1] == _DECLARED_FAMILY_NAME
            for base in indexed.declared_base_names
        ):
            family_roots[symbol] = indexed
            family_roots_by_simple_name[indexed.simple_name].append(indexed)
    if not family_roots:
        return ()

    member_records_by_symbol: dict[str, DeclaredFamilyMemberRecord] = {}
    all_lookups: list[NominalMemberLookupRecord] = []
    all_lookup_sites: list[FamilyLookupSiteRecord] = []
    for projection in projections:
        for member in projection.members:
            member_records_by_symbol[member.class_symbol] = member
        all_lookups.extend(projection.lookups)
        all_lookup_sites.extend(projection.lookup_sites)

    descendants_by_root: dict[str, frozenset[str]] = {}
    roots_by_member_symbol: dict[str, list[str]] = defaultdict(list)
    null_members_by_root: dict[str, list[DeclaredFamilyMemberRecord]] = defaultdict(list)
    concrete_members_by_root: dict[str, list[CompactIndexedClass]] = defaultdict(list)
    concrete_leaves_by_root: dict[str, list[CompactIndexedClass]] = defaultdict(list)
    concrete_named_by_root: dict[str, list[DeclaredFamilyMemberRecord]] = defaultdict(list)
    declared_names_by_root: dict[str, set[str]] = defaultdict(set)

    for root_symbol in family_roots:
        descendants = frozenset(class_index.descendant_symbols(root_symbol))
        descendants_by_root[root_symbol] = descendants
        roots_by_member_symbol[root_symbol].append(root_symbol)
        for desc_symbol in descendants:
            roots_by_member_symbol[desc_symbol].append(root_symbol)
            rec = member_records_by_symbol.get(desc_symbol)
            if rec is not None and rec.is_null_member:
                null_members_by_root[root_symbol].append(rec)
                continue
            desc_cls = class_index.classes_by_symbol.get(desc_symbol)
            if desc_cls is None or desc_cls.is_abstract:
                continue
            concrete_members_by_root[root_symbol].append(desc_cls)
            sub_descendants = class_index.descendant_symbols(desc_symbol)
            if not sub_descendants:
                concrete_leaves_by_root[root_symbol].append(desc_cls)
            if rec is not None and rec.declared_name:
                declared_names_by_root[root_symbol].add(rec.declared_name)
                if not sub_descendants:
                    concrete_named_by_root[root_symbol].append(rec)

    lookup_sites_by_root: dict[str, list[FamilyLookupSiteRecord]] = defaultdict(list)
    for site in all_lookup_sites:
        for root_symbol in site.resolved_root_symbols(
            roots_by_member_symbol, family_roots_by_simple_name
        ):
            lookup_sites_by_root[root_symbol].append(site)

    redecodes_by_root: dict[
        str, list[tuple[NominalMemberLookupRecord, CompactIndexedClass]]
    ] = defaultdict(list)
    for lookup in all_lookups:
        if _is_wire_frame_boundary(lookup.param_type_name, lookup.attr_names):
            continue
        param_symbols = class_index.symbols_by_simple_name.get(lookup.param_type_name, ())
        if not param_symbols:
            continue
        param_cls = class_index.classes_by_symbol.get(param_symbols[0])
        if param_cls is None:
            continue
        for root_symbol in lookup.resolved_root_symbols(
            roots_by_member_symbol, family_roots_by_simple_name
        ):
            if (
                param_cls.symbol == root_symbol
                or param_cls.symbol in descendants_by_root.get(root_symbol, frozenset())
            ):
                continue
            redecodes_by_root[root_symbol].append((lookup, param_cls))

    frozen_names_by_root = {
        root_symbol: frozenset(names)
        for root_symbol, names in declared_names_by_root.items()
        if names
    }
    foreign_overlap_by_root: dict[str, NarrowShadowOverlap] = {}
    for root_symbol, own_names in frozen_names_by_root.items():
        if not null_members_by_root.get(root_symbol):
            continue
        best_overlap: NarrowShadowOverlap | None = None
        for other_symbol, other_names in frozen_names_by_root.items():
            if other_symbol == root_symbol:
                continue
            if (
                other_symbol in descendants_by_root.get(root_symbol, frozenset())
                or root_symbol in descendants_by_root.get(other_symbol, frozenset())
            ):
                continue
            matched = _matching_foreign_keys(sorted(own_names), other_names)
            if matched and (
                best_overlap is None
                or len(matched) > len(best_overlap.overlapping_keys)
            ):
                best_overlap = NarrowShadowOverlap(
                    foreign_family=family_roots[other_symbol],
                    overlapping_keys=matched,
                )
        if best_overlap is not None:
            foreign_overlap_by_root[root_symbol] = best_overlap

    analyses: list[DeclaredFamilyMetaAnalysis] = []
    for root_symbol in sorted(family_roots):
        root_cls = family_roots[root_symbol]
        root_rec = member_records_by_symbol.get(root_symbol)
        overlap = foreign_overlap_by_root.get(root_symbol)
        analyses.append(
            DeclaredFamilyMetaAnalysis(
                family_root=root_cls,
                root_records=(root_rec,) if root_rec is not None else (),
                concrete_members=tuple(
                    sorted(
                        concrete_members_by_root.get(root_symbol, ()),
                        key=lambda item: (item.file_path, item.line),
                    )
                ),
                concrete_leaves=tuple(
                    sorted(
                        concrete_leaves_by_root.get(root_symbol, ()),
                        key=lambda item: (item.file_path, item.line),
                    )
                ),
                concrete_named_leaves=tuple(
                    sorted(
                        concrete_named_by_root.get(root_symbol, ()),
                        key=lambda rec: (rec.location.file_path, rec.location.line),
                    )
                ),
                null_members=tuple(
                    sorted(
                        null_members_by_root.get(root_symbol, ()),
                        key=lambda rec: (rec.location.file_path, rec.location.line),
                    )
                ),
                nominal_redecodes=tuple(
                    sorted(
                        redecodes_by_root.get(root_symbol, ()),
                        key=lambda item: (item[0].location.file_path, item[0].location.line),
                    )
                ),
                lookup_sites=tuple(
                    sorted(
                        lookup_sites_by_root.get(root_symbol, ()),
                        key=lambda site: (site.location.file_path, site.location.line),
                    )
                ),
                foreign_overlaps=(overlap,) if overlap is not None else (),
            )
        )
    return tuple(analyses)


class _DeclaredFamilyMetaInvariantDetector(
    CompactClassIndexMultiProjectionDetector,
    SourceDesignLeadRecipeSynthesizer,
):
    """Shared projection and focused-scope substrate for `DeclaredFamily` meta-invariants."""

    supports_focused_report_scope = True
    module_projection_families = (
        ShadowDeclaredFamilyModuleFamily,
        CompactModuleClassProjectionFamily,
    )

    @abstractmethod
    def _match_analysis(
        self, analysis: DeclaredFamilyMetaAnalysis
    ) -> tuple[str, tuple[SourceLocation, ...]] | None:
        raise NotImplementedError

    def _findings_from_analyses(
        self, analyses: Sequence[DeclaredFamilyMetaAnalysis]
    ) -> list[RefactorFinding]:
        findings: list[RefactorFinding] = []
        for analysis in analyses:
            matched = self._match_analysis(analysis)
            if matched is not None:
                summary, evidence = matched
                findings.append(self.build_finding(summary, evidence))
        return findings

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        projections = ShadowDeclaredFamilyModuleFamily.modules_in(projections_by_family)
        return self._findings_from_analyses(
            _analyze_declared_families(class_index, projections)
        )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        in_scope_paths = frozenset(
            module.file_path for module in modules if includes_path(module.path)
        )
        if not in_scope_paths:
            return []
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        projections = tuple(
            projection
            for module in modules.modules
            for projection in collect_family_items(
                module, ShadowDeclaredFamilyModuleFamily
            )
        )
        scoped = tuple(
            analysis
            for analysis in _analyze_declared_families(class_index, projections)
            if analysis.touches_scope(in_scope_paths)
        )
        return self._findings_from_analyses(scoped)


class ShadowDeclaredFamilyDetector(_DeclaredFamilyMetaInvariantDetector):
    """Invariant 1: detect `DeclaredFamily` lookups re-decoding already-nominal domain objects."""

    detector_id = "shadow_declared_family_side_table"

    source_change_reason = (
        "delete the parallel `DeclaredFamily` side-table and lift the capability as a "
        "mixin or method onto the existing higher-blast-radius parent class / nominal hierarchy"
    )

    finding_spec = finding_spec_template(
        PatternId.SHADOW_DECLARED_FAMILY_SIDE_TABLE,
        "Parallel DeclaredFamily side-table re-decodes an existing nominal hierarchy",
        "Re-decoding string attributes off an already-nominal domain object via "
        "`member_named(...)` / `member_or_default(...)` builds a parallel shadow dispatch table "
        "that avoids updating the real parent hierarchy. Delete the side-table and lift the "
        "capability as a mixin or method onto the existing higher-blast-radius parent class.",
        "a capability mixin or method lifted onto the existing nominal parent hierarchy",
        "a `DeclaredFamily` lookup (`member_named` / `member_or_default`) whose key expression "
        "is extracted from an attribute of an already-nominal repository-declared class",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _match_analysis(
        self, analysis: DeclaredFamilyMetaAnalysis
    ) -> tuple[str, tuple[SourceLocation, ...]] | None:
        if not analysis.nominal_redecodes:
            return None
        locations: list[SourceLocation] = [
            SourceLocation(
                analysis.family_root.file_path,
                analysis.family_root.line,
                analysis.family_root.qualname,
            )
        ]
        redecode_parts: list[str] = []
        for lookup, param_cls in analysis.nominal_redecodes:
            locations.append(
                SourceLocation(
                    lookup.location.file_path,
                    lookup.location.line,
                    f"{analysis.family_root.simple_name}.{lookup.function_name}",
                )
            )
            attrs = ", ".join(f"`.{attr}`" for attr in lookup.attr_names)
            redecode_parts.append(
                f"`{lookup.function_name}` re-decodes `{lookup.param_name}: "
                f"{param_cls.simple_name}` via {attrs}"
            )
        summary = (
            f"`{analysis.family_root.simple_name}` is a parallel shadow `DeclaredFamily` "
            f"side-table ({'; '.join(redecode_parts)}): delete this shadow lookup table "
            "and lift the capability as a shared mixin or method onto the existing "
            "higher-blast-radius parent hierarchy."
        )
        return summary, tuple(locations)


class LowCardinalityDeclaredFamilyDetector(_DeclaredFamilyMetaInvariantDetector):
    """Invariant 2: require real-axis cardinality on keyed/lookup `DeclaredFamily` tables."""

    detector_id = "low_cardinality_declared_family"

    source_change_reason = (
        "reject low-blast-radius 1-leaf or narrow shadow `DeclaredFamily` wrappers and fold "
        "the behavior into a capability mixin or default method on the parent class"
    )

    finding_spec = finding_spec_template(
        PatternId.LOW_CARDINALITY_DECLARED_FAMILY,
        "Low-cardinality DeclaredFamily disguises a narrow special-case branch",
        "A keyed/lookup `DeclaredFamily` with fewer than two genuine non-null concrete members "
        "(or 1-2 concrete leaves plus `NullMember` mirroring another `DeclaredFamily`'s keys) "
        "disguises a narrow `if` branch behind a registry wrapper. Fold the behavior into a "
        "capability mixin or default method on the shared parent class.",
        "a capability mixin or default method on the shared parent class (or >= 2 genuine "
        "non-null concrete members on an independent axis)",
        "a non-extensible lookup/sentinel `DeclaredFamily` with < 2 concrete non-null members, "
        "or 1-2 concrete leaves plus `NullMember` re-keying another `DeclaredFamily`",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _match_analysis(
        self, analysis: DeclaredFamilyMetaAnalysis
    ) -> tuple[str, tuple[SourceLocation, ...]] | None:
        if analysis.is_open_extension:
            return None

        concrete_count = len(analysis.concrete_members)
        leaf_count = len(analysis.concrete_leaves)
        is_single_member_dispatch = concrete_count == 1 and (
            bool(analysis.lookup_sites) or analysis.has_sentinel_null_member
        )
        is_narrow_foreign_shadow = (
            bool(analysis.null_members)
            and 0 < leaf_count <= _MAX_NARROW_SHADOW_LEAVES
            and bool(analysis.foreign_overlaps)
        )
        if not is_single_member_dispatch and not is_narrow_foreign_shadow:
            return None

        locations: list[SourceLocation] = [
            SourceLocation(
                analysis.family_root.file_path,
                analysis.family_root.line,
                analysis.family_root.qualname,
            )
        ]
        for member in analysis.concrete_members:
            locations.append(
                SourceLocation(member.file_path, member.line, member.qualname)
            )
        for null_member in analysis.null_members:
            locations.append(null_member.location)

        reasons: list[str] = []
        if is_single_member_dispatch:
            only_member = analysis.concrete_members[0].simple_name
            reasons.append(
                f"declares only 1 concrete non-null member (`{only_member}`) "
                "on a lookup/sentinel `DeclaredFamily`"
            )
        if is_narrow_foreign_shadow:
            for overlap in analysis.foreign_overlaps:
                locations.append(
                    SourceLocation(
                        overlap.foreign_family.file_path,
                        overlap.foreign_family.line,
                        overlap.foreign_family.qualname,
                    )
                )
                leaf_names = ", ".join(
                    f"`{leaf.simple_name}`" for leaf in analysis.concrete_leaves
                )
                null_names = ", ".join(
                    f"`{null.simple_name}`" for null in analysis.null_members
                )
                keys = ", ".join(f"`{key}`" for key in overlap.overlapping_keys)
                reasons.append(
                    f"declares only {leaf_count} concrete leaf(s) ({leaf_names}) plus "
                    f"`NullMember` fallback ({null_names}) re-keying "
                    f"`{overlap.foreign_family.simple_name}` domain keys ({keys})"
                )

        summary = (
            f"`{analysis.family_root.simple_name}` fails minimum real-axis cardinality "
            f"({'; '.join(reasons)}): reject low-blast-radius `DeclaredFamily` wrappers "
            "and fold this behavior into a capability mixin or default method on the "
            "shared parent class."
        )
        return summary, tuple(locations)


class InvertedNullPolicyFamilyDetector(_DeclaredFamilyMetaInvariantDetector):
    """Invariant 3: forbid `NullMember` silent opt-out fallbacks on policy/capability families."""

    detector_id = "inverted_null_policy_family"

    source_change_reason = (
        "enforce global-default plus explicit-exception polarity on the parent hierarchy "
        "so newly added or unmentioned siblings cannot silently opt out via `NullMember`"
    )

    finding_spec = finding_spec_template(
        PatternId.INVERTED_NULL_POLICY_FAMILY,
        "Inverted NullMember silent opt-out on a policy or capability DeclaredFamily",
        "A policy, limit, or capability `DeclaredFamily` that falls back to a `NullMember` "
        "no-op silently exempts every unmentioned or newly added sibling from the invariant. "
        "Enforce global-default plus explicit-exception polarity on the parent hierarchy so "
        "the shared parent provides the fleet default and only genuine exceptions opt out.",
        "global-default plus explicit-exception polarity on the shared parent hierarchy",
        "a policy/limit/capability `DeclaredFamily` declaring a `NullMember` fallback over "
        "an existing domain hierarchy or lookup table",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _match_analysis(
        self, analysis: DeclaredFamilyMetaAnalysis
    ) -> tuple[str, tuple[SourceLocation, ...]] | None:
        if not analysis.null_members or not analysis.is_policy_or_capability_family:
            return None
        has_domain_or_lookup_opt_out = any(
            (
                analysis.nominal_redecodes,
                analysis.foreign_overlaps,
                analysis.lookup_sites,
                analysis.has_sentinel_null_member,
            )
        )
        if not has_domain_or_lookup_opt_out:
            return None

        locations: list[SourceLocation] = [
            SourceLocation(
                analysis.family_root.file_path,
                analysis.family_root.line,
                analysis.family_root.qualname,
            )
        ]
        for null_member in analysis.null_members:
            locations.append(null_member.location)
        for overlap in analysis.foreign_overlaps:
            locations.append(
                SourceLocation(
                    overlap.foreign_family.file_path,
                    overlap.foreign_family.line,
                    overlap.foreign_family.qualname,
                )
            )
        for lookup, _ in analysis.nominal_redecodes:
            locations.append(lookup.location)

        null_names = ", ".join(f"`{m.simple_name}`" for m in analysis.null_members)
        target_names = ", ".join(
            f"`{overlap.foreign_family.simple_name}`"
            for overlap in analysis.foreign_overlaps
        )
        target_desc = f" over {target_names}" if target_names else ""
        summary = (
            f"`{analysis.family_root.simple_name}` uses an inverted `NullMember` fallback "
            f"({null_names}){target_desc} for a policy/capability family, letting unmentioned "
            "or newly added siblings silently opt out of the invariant: enforce "
            "global-default plus explicit-exception polarity on the parent hierarchy so the "
            "parent provides the fleet default and only genuine exceptions override/opt out."
        )
        return summary, tuple(locations)


__all__ = (
    "DeclaredFamilyMemberRecord",
    "DeclaredFamilyMetaAnalysis",
    "FamilyLookupSiteRecord",
    "InvertedNullPolicyFamilyDetector",
    "LowCardinalityDeclaredFamilyDetector",
    "NarrowShadowOverlap",
    "NominalMemberLookupRecord",
    "ShadowDeclaredFamilyDetector",
    "ShadowDeclaredFamilyModuleFamily",
    "ShadowDeclaredFamilyModuleProjection",
)
