"""Detector for parallel/shadow `DeclaredFamily` side-tables re-decoding nominal hierarchies."""

from __future__ import annotations

import ast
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
_MAX_NARROW_SHADOW_LEAVES = 2


@dataclass(frozen=True, slots=True)
class DeclaredFamilyMemberRecord(FastSlottedState):
    """Per-class `declared_name` and `NullMember` facts collected from one module."""

    class_symbol: str
    simple_name: str
    location: SourceLocation
    declared_name: str
    is_null_member: bool


@dataclass(frozen=True, slots=True)
class NominalMemberLookupRecord(FastSlottedState):
    """A `member_named` / `member_or_default` call fed by an attribute of a typed parameter."""

    location: SourceLocation
    enclosing_class_symbol: str
    function_name: str
    target_family_name: str
    target_is_cls: bool
    param_name: str
    param_type_name: str
    attr_names: tuple[str, ...]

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
class ShadowDeclaredFamilyModuleProjection(FastSlottedState):
    """Per-module summary of `DeclaredFamily` members and nominal re-decode lookups."""

    file_path: str
    module_name: str
    members: tuple[DeclaredFamilyMemberRecord, ...]
    lookups: tuple[NominalMemberLookupRecord, ...]


@dataclass(frozen=True, slots=True)
class NarrowShadowOverlap:
    """Overlap between a narrow 1-2 leaf `NullMember` side-table and another `DeclaredFamily`."""

    foreign_family: CompactIndexedClass
    overlapping_keys: tuple[str, ...]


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


def _extract_annotated_class_name(annotation: ast.expr) -> str:
    """Return the simple class name from a parameter type annotation, or empty string."""
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        return _extract_string_annotation_name(annotation.value)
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


def _lookup_receiver(call: ast.Call) -> tuple[str, bool] | None:
    func = call.func
    if not isinstance(func, ast.Attribute):
        return None
    if func.attr not in _LOOKUP_METHODS or not call.args:
        return None
    receiver = func.value
    if isinstance(receiver, ast.Name):
        return (receiver.id, receiver.id == "cls")
    if isinstance(receiver, ast.Attribute):
        return (receiver.attr, False)
    return None


def _declared_name_literal(stmt: ast.ClassDef) -> str:
    for kw in stmt.keywords:
        if kw.arg != "declared_name":
            continue
        val = kw.value
        if isinstance(val, ast.Constant) and isinstance(val.value, str):
            return val.value
    return ""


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
) -> list[NominalMemberLookupRecord]:
    params: dict[str, str] = {}
    all_args = (
        list(func.args.posonlyargs)
        + list(func.args.args)
        + list(func.args.kwonlyargs)
    )
    for arg in all_args:
        if arg.arg in {"self", "cls"}:
            continue
        if arg.annotation is not None:
            type_name = _extract_annotated_class_name(arg.annotation)
            if type_name:
                params[arg.arg] = type_name
    if not params:
        return []

    var_sources = _collect_var_sources(func, params)
    lookups: list[NominalMemberLookupRecord] = []
    for node in ast.walk(func):
        if not isinstance(node, ast.Call):
            continue
        receiver = _lookup_receiver(node)
        if receiver is None:
            continue
        target_family_name, target_is_cls = receiver
        if target_is_cls and not enclosing_class_symbol:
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
                    location=SourceLocation(file_path, node.lineno, func.name),
                    enclosing_class_symbol=enclosing_class_symbol,
                    function_name=func.name,
                    target_family_name=target_family_name,
                    target_is_cls=target_is_cls,
                    param_name=param_name,
                    param_type_name=params[param_name],
                    attr_names=tuple(attrs),
                )
            )
    return lookups


class ShadowDeclaredFamilyModuleFamily(
    CollectedFamily[ShadowDeclaredFamilyModuleProjection]
):
    """Per-module projection of `DeclaredFamily` members and nominal `member_named` lookups."""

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
                    declared_name = _declared_name_literal(stmt)
                    is_null_member = any(
                        _base_simple_name(base) == _NULL_MEMBER_NAME
                        for base in stmt.bases
                    )
                    if declared_name or is_null_member:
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
                                is_null_member=is_null_member,
                            )
                        )
                    visit_body(stmt.body, next_stack)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    lookups.extend(
                        _collect_function_lookups(
                            stmt,
                            file_path=parsed_module.file_path,
                            enclosing_class_symbol=enclosing_symbol,
                        )
                    )

        visit_body(parsed_module.module.body, ())
        if not members and not lookups:
            return []
        return [
            ShadowDeclaredFamilyModuleProjection(
                file_path=parsed_module.file_path,
                module_name=parsed_module.module_name,
                members=tuple(members),
                lookups=tuple(lookups),
            )
        ]


@dataclass(frozen=True, slots=True)
class ShadowDeclaredFamilyCandidate:
    """One parallel/shadow `DeclaredFamily` side-table flagged by Prong A and/or Prong B."""

    family_root: CompactIndexedClass
    nominal_redecodes: tuple[tuple[NominalMemberLookupRecord, CompactIndexedClass], ...]
    narrow_null_members: tuple[DeclaredFamilyMemberRecord, ...]
    narrow_concrete_members: tuple[DeclaredFamilyMemberRecord, ...]
    narrow_overlaps: tuple[NarrowShadowOverlap, ...]

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        locations: list[SourceLocation] = [
            SourceLocation(
                self.family_root.file_path,
                self.family_root.line,
                self.family_root.qualname,
            )
        ]
        for lookup, _ in self.nominal_redecodes:
            locations.append(
                SourceLocation(
                    lookup.location.file_path,
                    lookup.location.line,
                    f"{self.family_root.simple_name}.{lookup.function_name}",
                )
            )
        for member in self.narrow_concrete_members:
            locations.append(member.location)
        for overlap in self.narrow_overlaps:
            locations.append(
                SourceLocation(
                    overlap.foreign_family.file_path,
                    overlap.foreign_family.line,
                    overlap.foreign_family.qualname,
                )
            )
        return tuple(locations)

    def describe_reasons(self) -> str:
        reasons: list[str] = []
        if self.nominal_redecodes:
            redecode_parts = [
                f"`{lookup.function_name}` re-decodes `{lookup.param_name}: {param_cls.simple_name}` "
                f"via {', '.join(f'`.{attr}`' for attr in lookup.attr_names)}"
                for lookup, param_cls in self.nominal_redecodes
            ]
            reasons.append("; ".join(redecode_parts))
        for overlap in self.narrow_overlaps:
            leaf_names = ", ".join(
                f"`{member.simple_name}`" for member in self.narrow_concrete_members
            )
            null_names = ", ".join(
                f"`{member.simple_name}`" for member in self.narrow_null_members
            )
            keys = ", ".join(f"`{key}`" for key in overlap.overlapping_keys)
            reasons.append(
                f"declares only {len(self.narrow_concrete_members)} concrete leaf(s) "
                f"({leaf_names}) plus `NullMember` fallback ({null_names}) re-keying "
                f"`{overlap.foreign_family.simple_name}` domain keys ({keys})"
            )
        return "; ".join(reasons)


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


def _is_narrow_shadow_root(
    null_members: Sequence[DeclaredFamilyMemberRecord],
    concrete_named: Sequence[DeclaredFamilyMemberRecord],
    leaf_count: int,
) -> bool:
    return bool(null_members) and bool(concrete_named) and 0 < leaf_count <= _MAX_NARROW_SHADOW_LEAVES


def _shadow_declared_family_candidates(
    class_index: CompactClassFamilyIndex,
    projections: Sequence[ShadowDeclaredFamilyModuleProjection],
    *,
    in_scope_paths: frozenset[str] | None = None,
) -> tuple[ShadowDeclaredFamilyCandidate, ...]:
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
    for projection in projections:
        for member in projection.members:
            member_records_by_symbol[member.class_symbol] = member
        all_lookups.extend(projection.lookups)

    descendants_by_root: dict[str, frozenset[str]] = {}
    roots_by_member_symbol: dict[str, list[str]] = defaultdict(list)
    null_members_by_root: dict[str, list[DeclaredFamilyMemberRecord]] = defaultdict(list)
    concrete_named_by_root: dict[str, list[DeclaredFamilyMemberRecord]] = defaultdict(list)
    concrete_leaf_count_by_root: dict[str, int] = defaultdict(int)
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
            sub_descendants = class_index.descendant_symbols(desc_symbol)
            if not sub_descendants:
                concrete_leaf_count_by_root[root_symbol] += 1
            if rec is not None and rec.declared_name:
                declared_names_by_root[root_symbol].add(rec.declared_name)
                if not sub_descendants:
                    concrete_named_by_root[root_symbol].append(rec)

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

    narrow_hits_by_root: dict[str, NarrowShadowOverlap] = {}
    frozen_names_by_root = {
        root_symbol: frozenset(names)
        for root_symbol, names in declared_names_by_root.items()
        if names
    }
    for root_symbol in family_roots:
        root_nulls = null_members_by_root.get(root_symbol, ())
        concrete_named = concrete_named_by_root.get(root_symbol, ())
        leaf_count = concrete_leaf_count_by_root.get(root_symbol, 0)
        if not _is_narrow_shadow_root(root_nulls, concrete_named, leaf_count):
            continue
        own_keys = [rec.declared_name for rec in concrete_named if rec.declared_name]
        best_overlap: NarrowShadowOverlap | None = None
        for other_symbol, other_names in frozen_names_by_root.items():
            if other_symbol == root_symbol:
                continue
            if (
                other_symbol in descendants_by_root.get(root_symbol, frozenset())
                or root_symbol in descendants_by_root.get(other_symbol, frozenset())
            ):
                continue
            matched = _matching_foreign_keys(own_keys, other_names)
            if matched and (
                best_overlap is None
                or len(matched) > len(best_overlap.overlapping_keys)
            ):
                best_overlap = NarrowShadowOverlap(
                    foreign_family=family_roots[other_symbol],
                    overlapping_keys=matched,
                )
        if best_overlap is not None:
            narrow_hits_by_root[root_symbol] = best_overlap

    flagged_roots = sorted(set(redecodes_by_root) | set(narrow_hits_by_root))
    candidates: list[ShadowDeclaredFamilyCandidate] = []
    for root_symbol in flagged_roots:
        root_cls = family_roots[root_symbol]
        redecodes = tuple(
            sorted(
                redecodes_by_root.get(root_symbol, ()),
                key=lambda item: (item[0].location.file_path, item[0].location.line),
            )
        )
        overlap = narrow_hits_by_root.get(root_symbol)
        overlaps = (overlap,) if overlap is not None else ()
        sorted_nulls = tuple(
            sorted(
                null_members_by_root.get(root_symbol, ()),
                key=lambda rec: (rec.location.file_path, rec.location.line),
            )
        )
        sorted_concretes = tuple(
            sorted(
                concrete_named_by_root.get(root_symbol, ()),
                key=lambda rec: (rec.location.file_path, rec.location.line),
            )
        )
        if in_scope_paths is not None:
            candidate_paths = {root_cls.file_path}
            candidate_paths.update(lookup.location.file_path for lookup, _ in redecodes)
            candidate_paths.update(member.location.file_path for member in sorted_concretes)
            if not (candidate_paths & in_scope_paths):
                continue
        candidates.append(
            ShadowDeclaredFamilyCandidate(
                family_root=root_cls,
                nominal_redecodes=redecodes,
                narrow_null_members=sorted_nulls,
                narrow_concrete_members=sorted_concretes,
                narrow_overlaps=overlaps,
            )
        )
    return tuple(candidates)


class ShadowDeclaredFamilyDetector(
    CompactClassIndexMultiProjectionDetector,
    SourceDesignLeadRecipeSynthesizer,
):
    """Detect parallel/shadow `DeclaredFamily` side-tables re-decoding nominal hierarchies."""

    detector_id = "shadow_declared_family_side_table"
    supports_focused_report_scope = True
    module_projection_families = (
        ShadowDeclaredFamilyModuleFamily,
        CompactModuleClassProjectionFamily,
    )

    source_change_reason = (
        "delete the parallel `DeclaredFamily` side-table and lift the capability as a "
        "mixin or method onto the existing higher-blast-radius parent class / nominal hierarchy"
    )

    finding_spec = finding_spec_template(
        PatternId.SHADOW_DECLARED_FAMILY_SIDE_TABLE,
        "Parallel DeclaredFamily side-table re-decodes an existing nominal hierarchy",
        "Wrapping a narrow special case in a parallel `DeclaredFamily` + `NullMember` lookup "
        "table or re-decoding string attributes off an already-nominal domain object via "
        "`member_named(...)` avoids updating the real parent hierarchy and hides behavior behind "
        "a shadow dispatch table. Lift the capability as a mixin or method onto the existing "
        "higher-blast-radius parent class and delete the side-table.",
        "a capability mixin or method lifted onto the existing nominal parent hierarchy",
        "a `DeclaredFamily` lookup (`member_named` / `member_or_default`) re-decoding attributes "
        "of a repository-declared nominal class, or a 1-2 leaf + `NullMember` `DeclaredFamily` "
        "re-keying another `DeclaredFamily`'s `declared_name` domain",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _finding_for_candidate(
        self, candidate: ShadowDeclaredFamilyCandidate
    ) -> RefactorFinding:
        return self.build_finding(
            f"`{candidate.family_root.simple_name}` is a parallel shadow `DeclaredFamily` "
            f"side-table ({candidate.describe_reasons()}): delete this shadow lookup table "
            "and lift the capability as a shared mixin or method onto the existing "
            "higher-blast-radius parent hierarchy.",
            candidate.evidence,
        )

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        projections = ShadowDeclaredFamilyModuleFamily.modules_in(projections_by_family)
        return [
            self._finding_for_candidate(candidate)
            for candidate in _shadow_declared_family_candidates(class_index, projections)
        ]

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
        return [
            self._finding_for_candidate(candidate)
            for candidate in _shadow_declared_family_candidates(
                class_index, projections, in_scope_paths=in_scope_paths
            )
        ]


__all__ = (
    "DeclaredFamilyMemberRecord",
    "NarrowShadowOverlap",
    "NominalMemberLookupRecord",
    "ShadowDeclaredFamilyCandidate",
    "ShadowDeclaredFamilyDetector",
    "ShadowDeclaredFamilyModuleFamily",
    "ShadowDeclaredFamilyModuleProjection",
)
