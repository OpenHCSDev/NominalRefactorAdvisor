"""Derive literal collections and uniform-constant dicts from closed class-family authorities.

Handles `semantic_mirror_without_descent` registration-mirror findings whose projection is
an assignment of a literal tuple, list, set, frozenset, or uniform-constant dict matching
the exact closed-module members or registry keys of an `AutoRegisterMeta` or `DeclaredFamily`
root class.
"""

from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.class_families.parsed_index import (
    ClassFamilyIndex,
    IndexedClass,
)
from nominal_refactor_advisor.codemod_authority_claims import AstTargetAuthorityClaim
from nominal_refactor_advisor.codemod_payload import (
    CodemodPayloadRecord,
    PayloadRecordValueCodec,
    RequiredIntegerPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.autoregister import (
    AutoRegisterClassRegistryConcept,
)
from nominal_refactor_advisor.refactors.mapping_read_decode import (
    OutcomeBackedSemanticMirrorRecipeBuilder,
    SemanticMirrorBuilderOutcome,
    _immutable_constant_repr,
    _import_edit_for_class,
    _name_conflicts_in_module,
)
from nominal_refactor_advisor.refactors.semantic_mirror import (
    RegistrationSemanticMirrorRecipeBuilder,
    SemanticMirrorImportBoundary,
    SemanticMirrorOperationTargets,
    SemanticMirrorRecipeSeedLocations,
)
from nominal_refactor_advisor.semantic_descent import (
    AutoRegisterClassAuthority,
    SemanticAuthorityKind,
)

_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


@dataclass(frozen=True)
class FamilyCollectionProjectionSpec(CodemodPayloadRecord):
    """One literal collection/dict assignment site mirroring a closed class family."""

    file_path: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    symbol: str = codemod_payload_field(RequiredStringPayloadValueCodec())


class _CollectionShape(ABC):
    """Nominal shape of a literal collection container (tuple, list, set, frozenset)."""

    def matches_items(
        self,
        items: tuple[str, ...],
        expected: tuple[str, ...],
    ) -> bool:
        return items == expected

    @abstractmethod
    def wrap_expr(self, base_expr: str, *, already_tuple: bool) -> str:
        raise NotImplementedError

    @abstractmethod
    def comprehension_expr(self, generator_clause: str) -> str:
        raise NotImplementedError


class _UnorderedCollectionShape(_CollectionShape):
    """Collection shape whose equality is order-independent (set, frozenset)."""

    def matches_items(
        self,
        items: tuple[str, ...],
        expected: tuple[str, ...],
    ) -> bool:
        return len(items) == len(expected) and set(items) == set(expected)


class _TupleShape(_CollectionShape):
    def wrap_expr(self, base_expr: str, *, already_tuple: bool) -> str:
        if already_tuple:
            return base_expr
        return f"tuple({base_expr})"

    def comprehension_expr(self, generator_clause: str) -> str:
        return f"tuple({generator_clause})"


class _ListShape(_CollectionShape):
    def wrap_expr(self, base_expr: str, *, already_tuple: bool) -> str:
        del already_tuple
        return f"list({base_expr})"

    def comprehension_expr(self, generator_clause: str) -> str:
        return f"[{generator_clause}]"


class _SetShape(_UnorderedCollectionShape):
    def wrap_expr(self, base_expr: str, *, already_tuple: bool) -> str:
        del already_tuple
        return f"set({base_expr})"

    def comprehension_expr(self, generator_clause: str) -> str:
        return f"{{{generator_clause}}}"


class _FrozensetShape(_UnorderedCollectionShape):
    def wrap_expr(self, base_expr: str, *, already_tuple: bool) -> str:
        del already_tuple
        return f"frozenset({base_expr})"

    def comprehension_expr(self, generator_clause: str) -> str:
        return f"frozenset({generator_clause})"


@dataclass(frozen=True)
class _FamilyMemberFact:
    class_name: str
    key_name: str
    string_attrs: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _ClosedFamilyModel:
    authority_name: str
    authority_file_path: str
    is_autoregister: bool
    members: tuple[_FamilyMemberFact, ...]
    last_member_end_line: int
    member_class_names: frozenset[str]

    def ordered_keys(self) -> tuple[str, ...]:
        return tuple(member.key_name for member in self.members)

    def ordered_class_names(self) -> tuple[str, ...]:
        return tuple(member.class_name for member in self.members)

    def keys_expr(self) -> str:
        if self.is_autoregister:
            return f"{self.authority_name}.__registry__"
        return f"{self.authority_name}.names()"

    def classes_expr(self) -> str:
        if self.is_autoregister:
            return f"{self.authority_name}.__registry__.values()"
        return f"{self.authority_name}.members_with({self.authority_name})"


@dataclass(frozen=True)
class _LocatedAssignment:
    stmt: ast.Assign | ast.AnnAssign
    value: ast.expr
    enclosing_class_names: frozenset[str]
    at_module_top_level: bool


def _snake_case_name(raw: str) -> str:
    return _CAMEL_BOUNDARY_RE.sub("_", raw).lower()


def _class_keyword_literal_str(class_node: ast.ClassDef, kw_name: str) -> tuple[bool, str]:
    """Return `(found, value_or_empty)` for a class keyword argument."""

    for kw in class_node.keywords:
        if kw.arg != kw_name:
            continue
        match kw.value:
            case ast.Constant(value=str() as text):
                return True, text
        return True, ""
    return False, ""


def _class_keyword_is_none(class_node: ast.ClassDef, kw_name: str) -> bool:
    for kw in class_node.keywords:
        if kw.arg != kw_name:
            continue
        match kw.value:
            case ast.Constant(value=None):
                return True
        return False
    return False


def _class_string_attr_assignments(class_node: ast.ClassDef) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for stmt in class_node.body:
        match stmt:
            case ast.Assign(
                targets=[ast.Name(id=attr_name)],
                value=ast.Constant(value=str() as str_val),
            ):
                attrs[attr_name] = str_val
            case ast.AnnAssign(
                target=ast.Name(id=attr_name),
                value=ast.Constant(value=str() as str_val),
            ):
                attrs[attr_name] = str_val
    return attrs


def _has_declared_family_base(class_node: ast.ClassDef) -> bool:
    declared_family_name = DeclaredFamily.__name__
    for base in class_node.bases:
        chain = ExpressionReference.decoded(
            base.value if isinstance(base, ast.Subscript) else base
        ).attribute_chain
        if chain and chain[-1] == declared_family_name:
            return True
    return False


def _has_autoregister_metaclass(class_node: ast.ClassDef) -> bool:
    try:
        operand = AutoRegisterClassAuthority(class_node).metaclass_operand
    except ValueError:
        return False
    chain = ExpressionReference.decoded(operand).attribute_chain
    return bool(chain) and chain[-1] == "AutoRegisterMeta"


def _resolve_registry_key_attr(
    class_index: ClassFamilyIndex,
    authority_symbol: str,
    authority_node: ast.ClassDef,
) -> str:
    direct = AutoRegisterClassAuthority(authority_node).registry_key_attribute
    if direct:
        return direct
    for anc_sym in class_index.ancestor_symbols(authority_symbol):
        anc_indexed = class_index.class_for(anc_sym)
        if anc_indexed is None:
            continue
        anc_key = AutoRegisterClassAuthority(anc_indexed.node).registry_key_attribute
        if anc_key:
            return anc_key
    raise NeedsInput(
        f"AutoRegisterMeta authority `{authority_node.name}` declares no `__registry_key__` attribute",
        NeededInput.PROOF,
    )


def _collect_closed_descendants(
    class_index: ClassFamilyIndex,
    authority_symbol: str,
    authority_file_path: str,
    authority_name: str,
) -> list[IndexedClass]:
    descendants: list[IndexedClass] = []
    for sym, indexed in class_index.classes_by_symbol.items():
        if sym == authority_symbol:
            continue
        if authority_symbol not in class_index.ancestor_symbols(sym):
            continue
        if indexed.file_path != authority_file_path:
            raise NeedsInput(
                f"family `{authority_name}` has descendant `{indexed.qualname}` outside `{authority_file_path}`",
                NeededInput.PROOF,
            )
        descendants.append(indexed)
    descendants.sort(key=lambda item: item.node.lineno)
    return descendants


def _resolve_closed_family_model(
    snapshot: CodemodSourceSnapshot,
    authority: ResolvedClassTarget,
) -> _ClosedFamilyModel:
    if "." in authority.qualname:
        raise NeedsInput(
            f"family authority `{authority.qualname}` is not a top-level class",
            NeededInput.SOURCE_CHANGE,
        )
    class_index = snapshot.required_class_family_index
    authority_symbol = class_index.symbol_for(
        file_path=authority.file_path,
        qualname=authority.qualname,
    )
    if authority_symbol is None:
        raise NeedsInput(
            f"family authority `{authority.qualname}` is missing from class index",
            NeededInput.PROOF,
        )

    is_autoregister = _has_autoregister_metaclass(authority.node) and AutoRegisterClassAuthority(
        authority.node
    ).declares_registry
    is_declared_family = _has_declared_family_base(authority.node)
    if not is_autoregister and not is_declared_family:
        raise NeedsInput(
            f"authority `{authority.qualname}` is neither a root AutoRegisterMeta nor {DeclaredFamily.__name__} class",
            NeededInput.PROOF,
        )

    descendants = _collect_closed_descendants(
        class_index,
        authority_symbol,
        authority.file_path,
        authority.name,
    )
    if not descendants:
        raise NeedsInput(
            f"family `{authority.qualname}` has no scanned concrete descendants",
            NeededInput.PROOF,
        )

    last_end_line = max(
        (authority.node.end_lineno or authority.node.lineno),
        *(desc.node.end_lineno or desc.node.lineno for desc in descendants),
    )
    member_class_names = frozenset({authority.name, *(desc.simple_name for desc in descendants)})
    members: list[_FamilyMemberFact] = []

    if is_autoregister:
        key_attr = _resolve_registry_key_attr(class_index, authority_symbol, authority.node)
        seen_keys: set[str] = set()
        for desc in descendants:
            attrs = _class_string_attr_assignments(desc.node)
            if key_attr not in attrs:
                continue
            key_str = attrs[key_attr]
            if key_str in seen_keys:
                raise NeedsInput(
                    f"family `{authority.qualname}` has duplicate registry key {key_str!r}",
                    NeededInput.PROOF,
                )
            seen_keys.add(key_str)
            members.append(
                _FamilyMemberFact(
                    class_name=desc.simple_name,
                    key_name=key_str,
                    string_attrs=tuple(sorted(attrs.items())),
                )
            )
    else:
        _, affix = _class_keyword_literal_str(authority.node, "affix")
        seen_keys = set()
        for desc in descendants:
            if _class_keyword_is_none(desc.node, "declared_name"):
                continue
            has_explicit, explicit_name = _class_keyword_literal_str(desc.node, "declared_name")
            if has_explicit:
                if not explicit_name:
                    raise NeedsInput(
                        f"member `{desc.qualname}` declares a non-literal `declared_name`",
                        NeededInput.PROOF,
                    )
                key_str = explicit_name
            else:
                stem = desc.simple_name
                if affix and stem.endswith(affix) and len(stem) > len(affix):
                    stem = stem[: -len(affix)]
                key_str = _snake_case_name(stem)
            if key_str in seen_keys:
                raise NeedsInput(
                    f"family `{authority.qualname}` has duplicate declared name {key_str!r}",
                    NeededInput.PROOF,
                )
            seen_keys.add(key_str)
            attrs = _class_string_attr_assignments(desc.node)
            members.append(
                _FamilyMemberFact(
                    class_name=desc.simple_name,
                    key_name=key_str,
                    string_attrs=tuple(sorted(attrs.items())),
                )
            )

    if len(members) < 2:
        raise NeedsInput(
            f"family `{authority.qualname}` has fewer than 2 registered concrete members",
            NeededInput.PROOF,
        )

    return _ClosedFamilyModel(
        authority_name=authority.name,
        authority_file_path=authority.file_path,
        is_autoregister=is_autoregister,
        members=tuple(members),
        last_member_end_line=last_end_line,
        member_class_names=member_class_names,
    )


def _locate_projection_assignment(
    module_node: ast.Module,
    spec: FamilyCollectionProjectionSpec,
) -> _LocatedAssignment:
    matches: list[_LocatedAssignment] = []

    def _walk_body(
        stmts: Sequence[ast.stmt],
        enclosing_classes: frozenset[str],
        is_top_level: bool,
    ) -> None:
        for stmt in stmts:
            match stmt:
                case ast.Assign(targets=[ast.Name(id=name)], value=val) if (
                    name == spec.symbol and stmt.lineno == spec.line
                ):
                    matches.append(
                        _LocatedAssignment(
                            stmt=stmt,
                            value=val,
                            enclosing_class_names=enclosing_classes,
                            at_module_top_level=is_top_level,
                        )
                    )
                case ast.AnnAssign(
                    target=ast.Name(id=name),
                    value=ast.expr() as val,
                ) if name == spec.symbol and stmt.lineno == spec.line:
                    matches.append(
                        _LocatedAssignment(
                            stmt=stmt,
                            value=val,
                            enclosing_class_names=enclosing_classes,
                            at_module_top_level=is_top_level,
                        )
                    )
                case ast.ClassDef(name=cls_name, body=body):
                    _walk_body(body, enclosing_classes | {cls_name}, False)
                case ast.FunctionDef(body=body) | ast.AsyncFunctionDef(body=body):
                    _walk_body(body, enclosing_classes, False)
                case ast.If(body=body, orelse=orelse) | ast.For(body=body, orelse=orelse) | ast.AsyncFor(
                    body=body, orelse=orelse
                ) | ast.While(body=body, orelse=orelse):
                    _walk_body(body, enclosing_classes, False)
                    _walk_body(orelse, enclosing_classes, False)
                case ast.With(body=body) | ast.AsyncWith(body=body):
                    _walk_body(body, enclosing_classes, False)
                case ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody) | ast.TryStar(
                    body=body, handlers=handlers, orelse=orelse, finalbody=finalbody
                ):
                    _walk_body(body, enclosing_classes, False)
                    for handler in handlers:
                        _walk_body(handler.body, enclosing_classes, False)
                    _walk_body(orelse, enclosing_classes, False)
                    _walk_body(finalbody, enclosing_classes, False)

    _walk_body(module_node.body, frozenset(), True)
    if len(matches) != 1:
        raise NeedsInput(
            f"projection `{spec.symbol}` at {spec.file_path}:{spec.line} is not a unique assignment",
            NeededInput.PROOF,
        )
    return matches[0]


def _decode_collection_container(expr: ast.expr) -> tuple[_CollectionShape, list[ast.expr]] | None:
    match expr:
        case ast.Tuple(elts=elts) if elts:
            return _TupleShape(), elts
        case ast.List(elts=elts) if elts:
            return _ListShape(), elts
        case ast.Set(elts=elts) if elts:
            return _SetShape(), elts
        case ast.Call(
            func=ast.Name(id="frozenset"),
            args=[ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts)],
            keywords=[],
        ) if elts:
            return _FrozensetShape(), elts
    return None


def _extract_string_collection(expr: ast.expr) -> tuple[_CollectionShape, tuple[str, ...]] | None:
    decoded = _decode_collection_container(expr)
    if decoded is None:
        return None
    shape, items = decoded
    strings: list[str] = []
    for item in items:
        match item:
            case ast.Constant(value=str() as text):
                strings.append(text)
            case _:
                return None
    return shape, tuple(strings)


def _extract_name_collection(expr: ast.expr) -> tuple[_CollectionShape, tuple[str, ...]] | None:
    decoded = _decode_collection_container(expr)
    if decoded is None:
        return None
    shape, items = decoded
    names: list[str] = []
    for item in items:
        match item:
            case ast.Name(id=name):
                names.append(name)
            case _:
                return None
    return shape, tuple(names)


def _extract_uniform_constant_dict(expr: ast.expr) -> tuple[tuple[str, ...], str] | None:
    """Return `(ordered_keys, constant_value_repr)` for a `{str: C, ...}` dict with uniform constant `C`."""

    if not isinstance(expr, ast.Dict) or not expr.keys:
        return None
    keys: list[str] = []
    const_reprs: set[str] = set()
    for key_node, val_node in zip(expr.keys, expr.values, strict=True):
        match key_node:
            case ast.Constant(value=str() as key_str):
                val_repr = _immutable_constant_repr(val_node)
                if val_repr is None:
                    return None
                keys.append(key_str)
                const_reprs.add(val_repr)
            case _:
                return None
    if len(const_reprs) != 1:
        return None
    return tuple(keys), next(iter(const_reprs))


def _derive_collection_rhs(
    value_expr: ast.expr,
    family: _ClosedFamilyModel,
) -> str:
    """Prove and render the derived RHS expression for `value_expr` from `family`."""

    ordered_keys = family.ordered_keys()
    ordered_classes = family.ordered_class_names()

    uniform_dict = _extract_uniform_constant_dict(value_expr)
    if uniform_dict is not None:
        dict_keys, const_repr = uniform_dict
        if dict_keys == ordered_keys:
            return f"{{key: {const_repr} for key in {family.keys_expr()}}}"

    str_coll = _extract_string_collection(value_expr)
    if str_coll is not None:
        shape, items = str_coll
        if shape.matches_items(items, ordered_keys):
            return shape.wrap_expr(
                family.keys_expr(),
                already_tuple=not family.is_autoregister,
            )
        common_attrs = set(dict(family.members[0].string_attrs))
        for member in family.members[1:]:
            common_attrs &= set(dict(member.string_attrs))
        for attr_name in sorted(common_attrs):
            attr_vals = tuple(dict(member.string_attrs)[attr_name] for member in family.members)
            if shape.matches_items(items, attr_vals):
                gen = f"member.{attr_name} for member in {family.classes_expr()}"
                return shape.comprehension_expr(gen)

    name_coll = _extract_name_collection(value_expr)
    if name_coll is not None:
        shape, names = name_coll
        if shape.matches_items(names, ordered_classes):
            return shape.wrap_expr(
                family.classes_expr(),
                already_tuple=not family.is_autoregister,
            )

    raise NeedsInput(
        f"literal collection does not match the exact closed members/keys of `{family.authority_name}`",
        NeededInput.PROOF,
    )


@dataclass(frozen=True, kw_only=True)
class DeriveFamilyCollectionOperation(RepositorySourceReprovedOperation):
    """Derive a literal collection or uniform-constant dict directly from a closed class family."""

    operation_key_value: ClassVar[str] = "derive_family_collection"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    projection: FamilyCollectionProjectionSpec = codemod_payload_field(
        PayloadRecordValueCodec(FamilyCollectionProjectionSpec)
    )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        authority = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        family = _resolve_closed_family_model(snapshot, authority)

        proj_file = self.projection.file_path
        proj_module = snapshot.module_nodes_by_file_path.get(proj_file)
        if proj_module is None or proj_file not in snapshot.sources_by_file_path:
            raise NeedsInput(
                f"projection source `{proj_file}` is unavailable",
                NeededInput.PROOF,
            )
        located = _locate_projection_assignment(proj_module, self.projection)
        if proj_file == authority.file_path:
            if located.enclosing_class_names & family.member_class_names:
                raise NeedsInput(
                    f"projection `{self.projection.symbol}` is evaluated inside `{authority.name}`'s own class body",
                    NeededInput.SOURCE_CHANGE,
                )
            if located.at_module_top_level and located.stmt.lineno <= family.last_member_end_line:
                raise NeedsInput(
                    f"module-level `{self.projection.symbol}` appears before `{authority.name}` finishes declaring its members",
                    NeededInput.SOURCE_CHANGE,
                )
        else:
            if authority.name.startswith("_"):
                raise NeedsInput(
                    f"family authority `{authority.qualname}` is module-private to `{authority.file_path}`",
                    NeededInput.SOURCE_CHANGE,
                )
            if _name_conflicts_in_module(snapshot, proj_file, authority.file_path, authority.name):
                raise NeedsInput(
                    f"authority name `{authority.name}` conflicts with an existing binding in `{proj_file}`",
                    NeededInput.SOURCE_CHANGE,
                )

        derived_rhs = _derive_collection_rhs(located.value, family)
        ast.parse(derived_rhs, mode="eval")

        rationale = self.rationale_text(
            f"Derive `{self.projection.symbol}` directly from `{authority.qualname}`."
        )
        import_edit = _import_edit_for_class(
            snapshot,
            proj_file,
            authority.file_path,
            authority.name,
            rationale,
        )
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[proj_file])
        start, end = geometry.required_node_offsets(located.value)
        body_edit = geometry.nominal_edit(
            file_path=proj_file,
            replacements=(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start,
                    end_offset=end,
                    replacement_source=derived_rhs,
                ),
            ),
            rationale=rationale,
        )
        edits: list[NominalSourceEdit] = [body_edit]
        if import_edit is not None:
            edits.append(import_edit)
        return tuple(edits)


@dataclass(frozen=True, kw_only=True)
class FamilyCollectionMirrorRecipeBuilder(
    OutcomeBackedSemanticMirrorRecipeBuilder,
    RegistrationSemanticMirrorRecipeBuilder,
    AutoRegisterClassRegistryConcept,
):
    """Auto-discovered builder deriving literal collections/dicts from AutoRegisterMeta or DeclaredFamily roots."""

    @cached_property
    def _outcome(self) -> SemanticMirrorBuilderOutcome:
        seed = SemanticMirrorRecipeSeedLocations.from_finding(self.finding)
        if seed is None:
            return SemanticMirrorBuilderOutcome(
                recipe=None,
                rejection_reason="family collection derivation requires projection and authority locations",
                rejection_needs=(NeededInput.PROOF,),
            )
        if ":" in seed.projection.symbol:
            return SemanticMirrorBuilderOutcome(
                recipe=None,
                rejection_reason="family collection derivation applies only to assigned literal collections",
                rejection_needs=(NeededInput.PROOF,),
            )
        import_boundary = SemanticMirrorImportBoundary.from_seed(seed, self)
        if import_boundary is None:
            return SemanticMirrorBuilderOutcome(
                recipe=None,
                rejection_reason="family collection derivation requires source-index-resolved files",
                rejection_needs=(NeededInput.PROOF,),
            )
        if import_boundary.import_would_create_cycle(self):
            return SemanticMirrorBuilderOutcome(
                recipe=None,
                rejection_reason="importing the family authority would create a module cycle",
                rejection_needs=(NeededInput.SOURCE_CHANGE,),
            )
        targets = SemanticMirrorOperationTargets.from_finding(self, self.finding)
        if targets is None:
            return SemanticMirrorBuilderOutcome(
                recipe=None,
                rejection_reason="family authority class could not be resolved in the source index",
                rejection_needs=(NeededInput.PROOF,),
            )
        authority_target = SourceRewriteTarget(
            file_path=targets.authority.file_path,
            qualname=targets.authority.qualname,
        )
        projection_spec = FamilyCollectionProjectionSpec(
            file_path=targets.projection_path,
            line=seed.projection.line,
            symbol=seed.projection.symbol,
        )
        operation = DeriveFamilyCollectionOperation(
            target=authority_target,
            projection=projection_spec,
        )
        authority_kind = (
            SemanticAuthorityKind.AUTOREGISTER_FAMILY
            if _has_autoregister_metaclass(targets.authority.node)
            else SemanticAuthorityKind.CLASS_FAMILY
        )
        try:
            recipe = (
                RefactorRecipe(
                    recipe_id=f"{self.finding.stable_id}-{operation.operation_key()}",
                    reason=(
                        f"Derive `{projection_spec.symbol}` directly from closed family "
                        f"`{targets.authority.qualname}`."
                    ),
                )
                .with_authority_claim(
                    AstTargetAuthorityClaim.from_target(
                        targets.authority.target,
                        authority_kind=authority_kind,
                    )
                )
                .with_proved_operation(operation, self)
            )
        except ValueError as error:
            return SemanticMirrorBuilderOutcome(
                recipe=None,
                rejection_reason=str(error),
                rejection_needs=NeedsInput.needs_of(error) or (NeededInput.PROOF,),
            )
        return SemanticMirrorBuilderOutcome(
            recipe=recipe,
            rejection_reason="family collection derivation has an executable recipe",
            rejection_needs=(),
        )


__all__ = (
    "DeriveFamilyCollectionOperation",
    "FamilyCollectionMirrorRecipeBuilder",
    "FamilyCollectionProjectionSpec",
)
