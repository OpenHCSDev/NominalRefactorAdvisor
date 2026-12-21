"""Adopt a shared mixin/capability base across target classes atomically."""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field as dataclass_field
import inspect
from itertools import islice
import keyword as keyword_module
from pathlib import Path
from typing import ClassVar, TypeVar

from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import (
    AstNodeVisitor,
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.codemod_authority_claims import (
    ast_target_authority_claim_from_target,
)
from nominal_refactor_advisor.codemod_progress import CodemodProgress
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordArrayValueCodec,
    StringArrayPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
)
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import (
    CodemodSelectorContext,
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_declaration_source import (
    ClassHeaderSpanSourceAuthority,
)
from nominal_refactor_advisor.codemod_source_edits import (
    Include,
    NominalSourceEdit,
    SourceNodeSpan,
    SourceSpanDeletion,
    SourceSpanEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.class_index import (
    CompactIndexedClass,
    CompactRepositoryPublicExposureIndex,
    DataclassFrozenness,
    NotStandardDataclass,
)
from nominal_refactor_advisor.class_mro import NativeMroBase
from nominal_refactor_advisor.installed_ancestry import (
    InstalledAncestry,
    installed_external_ancestry,
)
from nominal_refactor_advisor.refactors.answered_method import MroResolvedMember
from nominal_refactor_advisor.refactors.class_base import (
    BASES_READ_AT_CREATION,
    ClassAuthorityReferenceProof,
)
from nominal_refactor_advisor.refactors.member_rename import RenamedMember, declares
from nominal_refactor_advisor.refactors.import_pruning import (
    prune_imports_for_removed_statements,
)
from nominal_refactor_advisor.semantic_descent import (
    AuthorityClaim,
    SemanticAuthorityKind,
)
from functools import singledispatch


@singledispatch
def _class_body_member_name_probe(node: ast.AST) -> str | None:
    del node
    return None

@_class_body_member_name_probe.register(ast.FunctionDef)
def _class_body_member_name_probe_functiondef(node: ast.FunctionDef) -> str | None:
    return node.name

@_class_body_member_name_probe.register(ast.AsyncFunctionDef)
def _class_body_member_name_probe_asyncfunctiondef(node: ast.AsyncFunctionDef) -> str | None:
    return node.name

@_class_body_member_name_probe.register(ast.AnnAssign)
def _class_body_member_name_probe_annassign(node: ast.AnnAssign) -> str | None:
    return ExpressionReference.decoded(node.target).identifier

@_class_body_member_name_probe.register(ast.Assign)
def _class_body_member_name_probe_assign(node: ast.Assign) -> str | None:
    _result: str | None = None
    if len(node.targets) == 1:
        _result = ExpressionReference.decoded(node.targets[0]).identifier
    return _result


_OBJECT_BASE_SPELLINGS = frozenset(
    (NativeMroBase.OBJECT.value, NativeMroBase.OBJECT.python_type.__name__)
)
T = TypeVar("T")


def _declared_below(lower: ResolvedClassTarget, upper: ResolvedClassTarget) -> bool:
    """Whether `lower` is declared further down the same file than `upper`, so
    `upper` cannot name it as a base."""

    return lower.file_path == upper.file_path and lower.node.lineno > upper.node.lineno


def _class_body_member_names(class_node: ast.ClassDef) -> frozenset[str]:
    names: set[str] = set()
    for stmt in class_node.body:
        member_name = _class_body_member_name_probe(stmt)
        if member_name is not None:
            names.add(member_name)
    return frozenset(names)


_DATACLASS_FIELD_FN_NAME = dataclass_field.__name__
_DATACLASS_FIELD_PARAMS = tuple(inspect.signature(dataclass_field).parameters)
_DATACLASS_DEFAULT_KEYWORDS = frozenset(_DATACLASS_FIELD_PARAMS[:2])
_DATACLASS_KW_ONLY_KEYWORD = _DATACLASS_FIELD_PARAMS[-1]


@dataclass(frozen=True)
class _DeclaredFieldSpec:
    """Source-level contract of one direct `AnnAssign` dataclass field."""

    has_default: bool
    annotation: str
    value_expr: str | None


@dataclass(frozen=True)
class _EffectiveDataclassField(_DeclaredFieldSpec):
    """Resolved dataclass field contract along a linearized MRO."""

    name: str
    role: str
    binding: str


class _FieldCallDefaultProbe(ShallowAstNodeProbe):
    """Extract `has_default` and canonical value/metadata expression from `AnnAssign.value`."""

    def __init__(self, value: ast.expr) -> None:
        self.has_default = True
        self.canonical_value: str | None = ast.unparse(value)

    def visit_Call(self, node: ast.Call) -> None:
        ref_name = ExpressionReference.decoded(node.func).qualified_name or ""
        if ref_name.rpartition(".")[2] == _DATACLASS_FIELD_FN_NAME:
            self.has_default = any(
                kw.arg in _DATACLASS_DEFAULT_KEYWORDS for kw in node.keywords
            )
            kw_pairs = [
                (kw.arg, ast.unparse(kw.value))
                for kw in node.keywords
                if kw.arg
            ]
            if not node.args and len(kw_pairs) == len(node.keywords):
                kept = sorted(
                    (arg_name, arg_val)
                    for arg_name, arg_val in kw_pairs
                    if arg_name != _DATACLASS_KW_ONLY_KEYWORD
                )
                self.canonical_value = (
                    f"field({', '.join(f'{k}={v}' for k, v in kept)})"
                    if kept
                    else None
                )

    @classmethod
    def inspect_value(cls, value: ast.expr) -> tuple[bool, str | None]:
        probe = cls(value)
        probe.visit(value)
        return probe.has_default, probe.canonical_value


class _ClassFieldSpecsProbe(ShallowAstNodeProbe):
    """Collect `field_name -> _DeclaredFieldSpec` from direct `AnnAssign` statements."""

    def __init__(self) -> None:
        self.specs: dict[str, _DeclaredFieldSpec] = {}

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        name = ExpressionReference.decoded(node.target).identifier
        if name is not None:
            has_default, value_expr = next(
                (
                    _FieldCallDefaultProbe.inspect_value(optional_value)
                    for optional_value in optional_values(node)
                ),
                (False, None),
            )
            self.specs[name] = _DeclaredFieldSpec(
                has_default=has_default,
                annotation=ast.unparse(node.annotation),
                value_expr=value_expr,
            )

    @classmethod
    def collect(cls, class_node: ast.ClassDef) -> dict[str, _DeclaredFieldSpec]:
        probe = cls()
        for stmt in class_node.body:
            probe.visit(stmt)
        return probe.specs


class _QualnameClassFinder(ast.NodeVisitor):
    """Locate a `ClassDef` by dotted qualname within a parsed module."""

    def __init__(self, target_qualname: str) -> None:
        self._target = target_qualname
        self._stack: list[str] = []
        self._found: ast.ClassDef | None = None

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._stack.append(node.name)
        if ".".join(self._stack) == self._target:
            self._found = node
        else:
            self.generic_visit(node)
        self._stack.pop()

    def collect_field_specs(self, tree: ast.AST) -> dict[str, _DeclaredFieldSpec]:
        self.visit(tree)
        return {} if self._found is None else _ClassFieldSpecsProbe.collect(self._found)


def _installed_class_field_specs(
    anc_decl: CompactIndexedClass,
) -> dict[str, _DeclaredFieldSpec]:
    try:
        tree = ast.parse(Path(anc_decl.file_path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return {}
    return _QualnameClassFinder(anc_decl.qualname).collect_field_specs(tree)


def _effective_dataclass_field_contracts(
    snapshot: CodemodSourceSnapshot,
    mro_order: tuple[str, ...],
    *,
    dropped_by_symbol: Mapping[str, frozenset[str]] | None = None,
) -> tuple[_EffectiveDataclassField, ...] | None:
    """Return ordered effective dataclass field contracts along `mro_order`, or None if non-dataclass."""
    if not mro_order:
        return None
    compact_index = snapshot.compact_class_index
    leaf_decl = compact_index.class_for(mro_order[0])
    if leaf_decl is None:
        return None
    try:
        leaf_decl.dataclass_declaration.require_standard("dataclass field contract check")
    except NotStandardDataclass:
        return None
    dropped_map = dropped_by_symbol or {}
    family_classes = snapshot.required_class_family_index.classes_by_symbol
    contracts: dict[str, _EffectiveDataclassField] = {}
    for anc_sym in reversed(mro_order):
        anc_decl = compact_index.class_for(anc_sym) or compact_index.installed_class_declaration(
            anc_sym
        )
        if anc_decl is None:
            continue
        try:
            anc_dc = anc_decl.dataclass_declaration.require_standard("dataclass field contract check")
        except NotStandardDataclass:
            continue
        own_specs = (
            _ClassFieldSpecsProbe.collect(family_classes[anc_sym].node)
            if anc_sym in family_classes
            else _installed_class_field_specs(anc_decl)
        )
        dropped = dropped_map.get(anc_sym, frozenset())
        for fdecl in anc_dc.fields:
            if fdecl.name in dropped or not fdecl.role.contributes_semantic_field:
                continue
            spec = own_specs.get(fdecl.name)
            contracts[fdecl.name] = _EffectiveDataclassField(
                name=fdecl.name,
                role=str(fdecl.role),
                binding=str(fdecl.binding),
                annotation=spec.annotation if spec is not None else "",
                value_expr=spec.value_expr if spec is not None else None,
                has_default=spec.has_default if spec is not None else False,
            )
    return tuple(contracts.values())


def dataclass_field_contract_violation(
    snapshot: CodemodSourceSnapshot,
    old_order: tuple[str, ...],
    new_order: tuple[str, ...],
    *,
    dropped_by_symbol: Mapping[str, frozenset[str]] | None = None,
) -> str | None:
    """Verify adopting/rebasing preserves dataclass field order, annotations, defaults, metadata, and kw-only."""
    before = _effective_dataclass_field_contracts(snapshot, old_order)
    if before is None:
        return None
    after = _effective_dataclass_field_contracts(
        snapshot, new_order, dropped_by_symbol=dropped_by_symbol
    )
    if after is None or before == after:
        return None
    leaf_symbol = old_order[0]
    before_names = tuple(f.name for f in before)
    after_names = tuple(f.name for f in after)
    if before_names != after_names:
        missing = [n for n in before_names if n not in after_names]
        added = [n for n in after_names if n not in before_names]
        if missing or added:
            parts = []
            if missing:
                parts.append(f"drops fields {missing}")
            if added:
                parts.append(f"adds fields {added}")
            return f"dataclass `{leaf_symbol}` field set changes ({', '.join(parts)})"
        return (
            f"dataclass `{leaf_symbol}` field order changes from "
            f"{list(before_names)} to {list(after_names)}"
        )
    mismatches: list[str] = []
    for old_f, new_f in zip(before, after):
        diffs: list[str] = []
        if old_f.annotation != new_f.annotation:
            diffs.append(f"annotation `{old_f.annotation}` -> `{new_f.annotation}`")
        if old_f.binding != new_f.binding:
            diffs.append(f"kw_only/binding `{old_f.binding}` -> `{new_f.binding}`")
        if old_f.role != new_f.role:
            diffs.append(f"role `{old_f.role}` -> `{new_f.role}`")
        if old_f.value_expr != new_f.value_expr or old_f.has_default != new_f.has_default:
            diffs.append(f"default/metadata `{old_f.value_expr}` -> `{new_f.value_expr}`")
        if diffs:
            mismatches.append(f"`{old_f.name}` ({', '.join(diffs)})")
    if mismatches:
        return (
            f"dataclass `{leaf_symbol}` field contract changes on "
            + "; ".join(mismatches)
        )
    return None


def dataclass_mro_inheritance_violation(
    snapshot: CodemodSourceSnapshot,
    mro_order: tuple[str, ...],
    *,
    dropped_by_symbol: Mapping[str, frozenset[str]] | None = None,
) -> str | None:
    """Validate Python `dataclasses` inheritance rules along `mro_order`:
    1. Frozenness agreement across all dataclass entries in `mro_order`.
    2. No non-default positional `init=True` field follows a defaulted positional `init=True` field.
    Returns an explanation when `dataclasses` would raise `TypeError` at import, or None.
    """
    if not mro_order:
        return None
    compact_index = snapshot.compact_class_index
    leaf_symbol = mro_order[0]
    leaf_decl = compact_index.class_for(leaf_symbol)
    if leaf_decl is None:
        return None
    try:
        leaf_dc = leaf_decl.dataclass_declaration.require_standard("dataclass inheritance check")
    except NotStandardDataclass:
        return None

    dropped_map = dropped_by_symbol or {}
    family_classes = snapshot.required_class_family_index.classes_by_symbol
    frozenness_seen = [leaf_dc.frozenness]
    positional_defaults: dict[str, bool] = {}

    for anc_sym in reversed(mro_order):
        anc_decl = compact_index.class_for(anc_sym) or compact_index.installed_class_declaration(
            anc_sym
        )
        if anc_decl is None:
            continue
        try:
            anc_dc = anc_decl.dataclass_declaration.require_standard("dataclass inheritance check")
        except NotStandardDataclass:
            continue
        frozenness_seen.append(anc_dc.frozenness)
        own_specs = (
            _ClassFieldSpecsProbe.collect(family_classes[anc_sym].node)
            if anc_sym in family_classes
            else _installed_class_field_specs(anc_decl)
        )
        dropped = dropped_map.get(anc_sym, frozenset())
        for fdecl in anc_dc.fields:
            if fdecl.name in dropped or not fdecl.role.contributes_semantic_field:
                continue
            try:
                binds_positionally = fdecl.binds_by_position(anc_sym)
            except NeedsInput as exc:
                return str(exc)
            if not binds_positionally:
                continue
            spec = own_specs.get(fdecl.name)
            positional_defaults[fdecl.name] = spec.has_default if spec is not None else False

    if not DataclassFrozenness.agree(frozenness_seen):
        return (
            f"dataclass `{leaf_symbol}` mixes frozen and mutable dataclass bases in its MRO "
            f"(raises TypeError at import)"
        )
    first_default: str | None = None
    for field_name, has_default in positional_defaults.items():
        if has_default:
            if first_default is None:
                first_default = field_name
        elif first_default is not None:
            return (
                f"dataclass `{leaf_symbol}` would place non-default positional field "
                f"`{field_name}` after defaulted field `{first_default}` "
                f"(raises TypeError at import unless `kw_only=True`)"
            )
    return None


def _mixin_provides_member(
    snapshot: CodemodSourceSnapshot,
    mixin_class: ResolvedClassTarget,
    mixin_symbol: str,
    member_name: str,
) -> bool:
    """Whether `mixin_class` or any indexed ancestor in its MRO declares `member_name`."""

    if member_name in _class_body_member_names(mixin_class.node):
        return True
    family_index = snapshot.required_class_family_index
    verdicts = snapshot.class_overlap_verdicts
    for ancestor_symbol in family_index.ancestor_symbols(mixin_symbol):
        ancestor_body = verdicts.bodies.classes_by_symbol.get(ancestor_symbol)
        if ancestor_body is None:
            continue
        if member_name in ancestor_body.member_binding_names:
            return True
    return False


def _statement_indent(source_lines: tuple[str, ...], stmt: ast.stmt) -> str:
    line = source_lines[stmt.lineno - 1]
    stripped = line.lstrip(" \t")
    return line[: len(line) - len(stripped)]


class MixinPlacement(ABC):
    """Where an adopted mixin enters a class's direct bases."""

    label: ClassVar[str]
    rank: ClassVar[int]

    @staticmethod
    @abstractmethod
    def placed(mixin: T, kept: tuple[T, ...]) -> tuple[T, ...]: ...

    @classmethod
    def ordered(cls) -> tuple[type[MixinPlacement], ...]:
        return tuple(sorted(cls.__subclasses__(), key=lambda member: member.rank))


class LeadingPlacement(MixinPlacement):
    """Before every kept base: the mixin answers where the class's own dropped
    override answered, ahead of every parent."""

    label = "leading"
    rank = 0

    @staticmethod
    def placed(mixin: T, kept: tuple[T, ...]) -> tuple[T, ...]:
        return (mixin, *kept)


class TrailingPlacement(MixinPlacement):
    """After every kept base: existing parents keep answering shared names."""

    label = "trailing"
    rank = 1

    @staticmethod
    def placed(mixin: T, kept: tuple[T, ...]) -> tuple[T, ...]:
        return (*kept, mixin)


class MemberResolver:
    """Which class in a C3 order answers a member name. A native terminal
    (`object`, `ABC`) answers nothing a mixin is adopted for; a class NRA cannot
    read may answer any name."""

    def __init__(self, snapshot: CodemodSourceSnapshot) -> None:
        self._verdicts = snapshot.class_overlap_verdicts

    def own_members(self, symbol: str) -> frozenset[str]:
        """What the class itself declares."""

        return self._members(symbol) or frozenset()

    def _members(self, symbol: str) -> frozenset[str] | None:
        """What a scanned or installed class declares; None when NRA cannot read it."""

        declared = self._verdicts.ancestor(symbol)
        return None if declared is None else declared.member_binding_names

    def offered_members(self, mixin_order: tuple[str, ...]) -> frozenset[str]:
        return frozenset(
            name
            for symbol in mixin_order
            if NativeMroBase.for_qualified_name(symbol) is None
            for name in self._members(symbol) or ()
        )

    def answer(
        self, member: str, order: tuple[str, ...], own_members: frozenset[str]
    ) -> str | None:
        if member in own_members:
            return order[0]
        for symbol in order[1:]:
            if NativeMroBase.for_qualified_name(symbol) is not None:
                continue
            members = self._members(symbol)
            if members is None or member in members:
                return symbol
        return None

    def preserves(
        self,
        member: str,
        *,
        old_order: tuple[str, ...],
        new_order: tuple[str, ...],
        own_before: frozenset[str],
        own_after: frozenset[str],
        dropped: bool,
        mixin_lineage: frozenset[str],
    ) -> bool:
        new_answer = self.answer(member, new_order, own_after)
        if dropped:
            return (
                new_answer is not None
                and new_answer in mixin_lineage
                and self._members(new_answer) is not None
            )
        old_answer = self.answer(member, old_order, own_before)
        if old_answer is None:
            return new_answer is None or new_answer in mixin_lineage
        return old_answer == new_answer


def _winner_reads_declarations(_snapshot: CodemodSourceSnapshot, _lineage: tuple[str, ...], member: str) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef | ast.AnnAssign | ast.Assign]:
    """Each scanned body in the mixin's and the adopter's MRO that declares `member`."""

    classes = _snapshot.required_class_family_index.classes_by_symbol
    for symbol in dict.fromkeys(_lineage):
        if symbol not in classes:
            continue
        body = ResolvedClassTarget.from_rewrite_target(
            _snapshot,
            SourceRewriteTarget.for_symbol(
                classes[symbol].file_path, classes[symbol].qualname
            ),
        ).node.body
        yield from (statement for statement in body if declares(statement, member))


def _winner_reads_proof(_snapshot: CodemodSourceSnapshot, _adopter: ResolvedClassTarget, _lineage: tuple[str, ...], _proofs: dict[str, tuple[MroResolvedMember, ...]], member: str) -> tuple[MroResolvedMember, ...]:
    if member not in _proofs:
        _proofs[member] = tuple(
            MroResolvedMember(_snapshot, _adopter, declaration, member)
            for declaration in islice(_winner_reads_declarations(_snapshot, _lineage, member), 1)
        )
    return _proofs[member]


def _winner_reads_resolving(_snapshot: CodemodSourceSnapshot, _adopter: ResolvedClassTarget, _lineage: tuple[str, ...], _proofs: dict[str, tuple[MroResolvedMember, ...]], _resolving: dict[str, tuple[str, ...]], member: str) -> tuple[str, ...]:
    """The read that resolves `member` through the adopter family's MRO, or why
        none can be shown absent; none when every reader takes its own namespace."""

    if member not in _resolving:
        _resolving[member] = next(
            (proof.resolving_reads() for proof in _winner_reads_proof(_snapshot, _adopter, _lineage, _proofs, member)),
            (f"no class body NRA reads declares {member!r}",),
        )
    return _resolving[member]


def _winner_reads_own_namespace(_snapshot: CodemodSourceSnapshot, _adopter: ResolvedClassTarget, _lineage: tuple[str, ...], _proofs: dict[str, tuple[MroResolvedMember, ...]], member: str) -> tuple[str, ...]:
    return tuple(
        where for proof in _winner_reads_proof(_snapshot, _adopter, _lineage, _proofs, member) for where in proof.own_namespace_reads()
    )


_NARROW_RECEIVER_SUFFIX = "; it needs a narrowed or family-typed receiver"


def _clean_mro_read_reason(reason: str) -> str:
    if reason.endswith(_NARROW_RECEIVER_SUFFIX):
        return reason[: -len(_NARROW_RECEIVER_SUFFIX)]
    return reason


def _owner_transition(before_owner: str | None, after_owner: str | None) -> str:
    return f"{before_owner!r} -> {after_owner!r}" if before_owner != after_owner else ""


def _winner_reads_described(
    _snapshot: CodemodSourceSnapshot,
    _adopter: ResolvedClassTarget,
    _lineage: tuple[str, ...],
    _proofs: dict[str, tuple[MroResolvedMember, ...]],
    _resolving: dict[str, tuple[str, ...]],
    member: str,
    dropped: bool,
    transition: str,
) -> str:
    if dropped:
        return f"{member!r} ({transition})" if transition else repr(member)
    read_reason = _clean_mro_read_reason(
        _winner_reads_resolving(_snapshot, _adopter, _lineage, _proofs, _resolving, member)[0]
    )
    detail = f"{transition}; resolved through the MRO: {read_reason}" if transition else f"resolved through the MRO: {read_reason}"
    return f"{member!r} ({detail})"


def _parse_replace_members(
    specs: tuple[str, ...],
    drop_member_set: frozenset[str],
) -> tuple[tuple[str, str], ...]:
    """Parse and validate `old:new` member replacement specs."""

    pairs: list[tuple[str, str]] = []
    seen_old: set[str] = set()
    for raw in specs:
        if ":" not in raw:
            raise ValueError(
                f"Invalid replace_members entry {raw!r}: expected `old:new`"
            )
        old_name, new_name = (part.strip() for part in raw.split(":", 1))
        for name in (old_name, new_name):
            if not name.isidentifier() or keyword_module.iskeyword(name):
                raise ValueError(
                    f"Invalid replace_members entry {raw!r}: {name!r} is not a Python identifier"
                )
            if name.startswith("__"):
                raise ValueError(
                    f"Invalid replace_members entry {raw!r}: {name!r} is a dunder or mangled name"
                )
        if old_name == new_name:
            raise ValueError(
                f"Invalid replace_members entry {raw!r}: use --drop-method {old_name!r} when old and new names match"
            )
        if old_name in seen_old:
            raise ValueError(
                f"Duplicate replace_members source name {old_name!r}"
            )
        if old_name in drop_member_set:
            raise ValueError(
                f"Member {old_name!r} cannot be in both drop_members and replace_members"
            )
        seen_old.add(old_name)
        pairs.append((old_name, new_name))
    return tuple(pairs)





@dataclass(frozen=True)
class _SelfAttributeRead:
    """One `self.<attr>` load inside an adopted mixin method."""

    attr: str
    lineno: int


_NON_INSTANCE_METHOD_DECORATORS = frozenset(
    {"staticmethod", "classmethod", "abstractmethod"}
)
_DYNAMIC_GETATTR_MEMBERS = frozenset({"__getattr__", "__getattribute__"})
_SELF_SETATTR_CALLEES = frozenset({"setattr", "object.__setattr__"})
_ABSTRACT_BASE_SYMBOLS = frozenset(
    {"abc.ABC", "typing.Protocol", "typing_extensions.Protocol"}
)


class _DecoratorTargetProbe(ShallowAstNodeProbe):
    """Unwrap `@dec(...)` to `dec` without foreign-type switching."""

    def __init__(self, expr: ast.expr) -> None:
        self.target: ast.expr = expr

    def visit_Call(self, node: ast.Call) -> None:
        self.target = node.func


def _decorator_simple_name(decorator: ast.expr) -> str | None:
    probe = _DecoratorTargetProbe(decorator)
    probe.visit(decorator)
    qname = ExpressionReference.decoded(probe.target).qualified_name
    return qname.rsplit(".", 1)[-1] if qname is not None else None


def _self_parameter_name(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> str | None:
    for decorator in node.decorator_list:
        if _decorator_simple_name(decorator) in _NON_INSTANCE_METHOD_DECORATORS:
            return None
    positional = (*node.args.posonlyargs, *node.args.args)
    return positional[0].arg if positional else None


class _StringLiteralProbe(ShallowAstNodeProbe):
    """Extract string literal(s) from a constant or sequence literal expression."""

    def __init__(self) -> None:
        self.values: list[str] = []

    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value.__class__ is str:
            self.values.append(str(node.value))

    def _visit_sequence(self, node: ast.Tuple | ast.List | ast.Set) -> None:
        for elt in node.elts:
            self.visit(elt)

    visit_Tuple = _visit_sequence
    visit_List = _visit_sequence
    visit_Set = _visit_sequence


def _single_string_literal(expr: ast.expr) -> str | None:
    probe = _StringLiteralProbe()
    probe.visit(expr)
    return probe.values[0] if len(probe.values) == 1 else None


class _ContextRoleProbe(ShallowAstNodeProbe):
    """Classify an `ast.expr_context` as load or store via visitor dispatch."""

    def __init__(self) -> None:
        self.is_load = False
        self.is_store = False

    def visit_Load(self, node: ast.Load) -> None:
        del node
        self.is_load = True

    def visit_Store(self, node: ast.Store) -> None:
        del node
        self.is_store = True


class _MethodSelfAccessCollector(AstNodeVisitor):
    """Collect `self.<attr>` loads, stores, and `hasattr(self, ...)` guards in one method scope."""

    def __init__(self, self_name: str) -> None:
        self._self_name = self_name
        self.reads: list[_SelfAttributeRead] = []
        self.writes: set[str] = set()
        self.guarded: set[str] = set()

    def _skip_nested_scope(self, node: ast.AST) -> None:
        del node

    visit_FunctionDef = _skip_nested_scope
    visit_AsyncFunctionDef = _skip_nested_scope
    visit_ClassDef = _skip_nested_scope

    def visit_Call(self, node: ast.Call) -> None:
        if len(node.args) >= 2 and ExpressionReference.decoded(node.args[0]).identifier == self._self_name:
            attr = _single_string_literal(node.args[1])
            if attr is not None:
                callee = ExpressionReference.decoded(node.func).qualified_name
                if callee == "hasattr" and len(node.args) == 2:
                    self.guarded.add(attr)
                elif callee in _SELF_SETATTR_CALLEES:
                    self.writes.add(attr)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if ExpressionReference.decoded(node.value).identifier == self._self_name:
            role = _ContextRoleProbe()
            role.visit(node.ctx)
            if role.is_store:
                self.writes.add(node.attr)
            elif role.is_load and not (
                node.attr.startswith("__") and node.attr.endswith("__")
            ):
                self.reads.append(_SelfAttributeRead(attr=node.attr, lineno=node.lineno))
        self.generic_visit(node)


class _ClassBodyAttributesCollector(ShallowAstNodeProbe):
    """Collect attributes declared or assigned on `self` within one class body."""

    def __init__(self, excluded_members: frozenset[str] = frozenset()) -> None:
        self._excluded = excluded_members
        self.provided: set[str] = set()
        self.has_dynamic_getattr = False
        self.has_abstractmethod = False
        self.methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}

    def _record_method(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if node.name in self._excluded:
            return
        self.provided.add(node.name)
        self.methods[node.name] = node
        if node.name in _DYNAMIC_GETATTR_MEMBERS:
            self.has_dynamic_getattr = True
        if any(_decorator_simple_name(dec) == "abstractmethod" for dec in node.decorator_list):
            self.has_abstractmethod = True
        self_name = _self_parameter_name(node)
        if self_name is not None:
            collector = _MethodSelfAccessCollector(self_name)
            for body_stmt in node.body:
                collector.visit(body_stmt)
            self.provided.update(collector.writes)

    visit_FunctionDef = _record_method
    visit_AsyncFunctionDef = _record_method

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node.name not in self._excluded:
            self.provided.add(node.name)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        name = ExpressionReference.decoded(node.target).identifier
        if name is not None and name not in self._excluded:
            self.provided.add(name)

    def visit_Assign(self, node: ast.Assign) -> None:
        names = tuple(
            ident
            for target in node.targets
            if (ident := ExpressionReference.decoded(target).identifier) is not None
        )
        if self._excluded and any(name in self._excluded for name in names):
            return
        self.provided.update(names)
        if "__slots__" in names:
            slots = _StringLiteralProbe()
            slots.visit(node.value)
            self.provided.update(slots.values)


def _adopted_self_attribute_contract_class_node(_snapshot: CodemodSourceSnapshot, _class_nodes: dict[str, ast.ClassDef], symbol: str) -> ast.ClassDef | None:
    if symbol in _class_nodes:
        return _class_nodes[symbol]
    indexed = _snapshot.required_class_family_index.classes_by_symbol.get(symbol)
    if indexed is None:
        return None
    node = ResolvedClassTarget.from_rewrite_target(
        _snapshot,
        SourceRewriteTarget.for_symbol(indexed.file_path, indexed.qualname),
    ).node
    _class_nodes[symbol] = node
    return node


def _adopted_self_attribute_contract_collect_class(_snapshot: CodemodSourceSnapshot, _class_nodes: dict[str, ast.ClassDef], symbol: str, *, excluded_members: frozenset[str] = frozenset()) -> _ClassBodyAttributesCollector | None:
    node = _adopted_self_attribute_contract_class_node(_snapshot, _class_nodes, symbol)
    if node is None:
        return None
    collector = _ClassBodyAttributesCollector(excluded_members)
    for stmt in node.body:
        collector.visit(stmt)
    return collector


def _adopted_self_attribute_contract_provided_for_order(_snapshot: CodemodSourceSnapshot, _class_nodes: dict[str, ast.ClassDef], _unscanned, _installed_cache: dict[str, InstalledAncestry | None], order: tuple[str, ...], *, adopter_symbol: str, excluded_on_adopter: frozenset[str]) -> frozenset[str] | None:
    """All attributes known to exist on `self` along `order`, or None if unprovably dynamic."""

    provided: set[str] = set()
    classes = _snapshot.required_class_family_index.classes_by_symbol
    for symbol in order:
        if NativeMroBase.for_qualified_name(symbol) is not None:
            continue
        if symbol in classes:
            excluded = excluded_on_adopter if symbol == adopter_symbol else frozenset()
            collected = _adopted_self_attribute_contract_collect_class(_snapshot, _class_nodes, symbol, excluded_members=excluded)
            if collected is None or collected.has_dynamic_getattr:
                return None
            provided.update(collected.provided)
            continue
        ancestry = installed_external_ancestry(
            symbol, _unscanned, _installed_cache
        )
        if ancestry is None:
            return None
        contract = ancestry.self_attribute_contract(_DYNAMIC_GETATTR_MEMBERS)
        if contract is None:
            return None
        provided.update(contract)
    return frozenset(provided)


def _adopted_self_attribute_contract_is_abstract_class(_snapshot: CodemodSourceSnapshot, _class_nodes: dict[str, ast.ClassDef], symbol: str, order: tuple[str, ...] = ()) -> bool:
    if any(base in _ABSTRACT_BASE_SYMBOLS for base in order):
        return True
    collected = _adopted_self_attribute_contract_collect_class(_snapshot, _class_nodes, symbol)
    return collected is not None and collected.has_abstractmethod


def _adopted_self_attribute_contract_concrete_descendants_provide(_snapshot: CodemodSourceSnapshot, _class_nodes: dict[str, ast.ClassDef], _unscanned, _installed_cache: dict[str, InstalledAncestry | None], attr: str, adopter_symbol: str, overrides: dict[str, tuple[str, ...]]) -> bool:
    family_index = _snapshot.required_class_family_index
    verdicts = _snapshot.class_overlap_verdicts
    concrete_descendants = [
        descendant
        for descendant in sorted(family_index.descendant_symbols(adopter_symbol))
        if descendant in family_index.classes_by_symbol
        and not _adopted_self_attribute_contract_is_abstract_class(_snapshot, _class_nodes, descendant)
    ]
    if not concrete_descendants:
        return False
    for descendant in concrete_descendants:
        try:
            descendant_order = verdicts.linearized_with(descendant, overrides)
        except (NeedsInput, ValueError):
            return False
        descendant_provided = _adopted_self_attribute_contract_provided_for_order(_snapshot, _class_nodes, _unscanned, _installed_cache, 
            descendant_order,
            adopter_symbol="",
            excluded_on_adopter=frozenset(),
        )
        if descendant_provided is not None and attr not in descendant_provided:
            return False
    return True


def _adopted_self_attribute_contract_missing_reads(_snapshot: CodemodSourceSnapshot, _class_nodes: dict[str, ast.ClassDef], _unscanned, _installed_cache: dict[str, InstalledAncestry | None], *, adopter_symbol: str, old_order: tuple[str, ...], new_order: tuple[str, ...], overrides: dict[str, tuple[str, ...]], own_before: frozenset[str], own_after: frozenset[str], excluded_on_adopter: frozenset[str], offered: frozenset[str], drop_members: frozenset[str], mixin_lineage: frozenset[str], resolver: MemberResolver) -> tuple[str, ...]:
    required_reads: list[tuple[str, str, str, str, int]] = []
    classes = _snapshot.required_class_family_index.classes_by_symbol
    for member in sorted(offered | drop_members):
        provider = resolver.answer(member, new_order, own_after)
        if provider is None or provider not in mixin_lineage:
            continue
        if resolver.answer(member, old_order, own_before) == provider:
            continue
        provider_indexed = classes.get(provider)
        provider_collected = _adopted_self_attribute_contract_collect_class(_snapshot, _class_nodes, provider)
        if provider_indexed is None or provider_collected is None:
            continue
        method_node = provider_collected.methods.get(member)
        if method_node is None:
            continue
        self_name = _self_parameter_name(method_node)
        if self_name is None:
            continue
        access = _MethodSelfAccessCollector(self_name)
        for body_stmt in method_node.body:
            access.visit(body_stmt)
        for read in access.reads:
            if read.attr in access.guarded or read.attr in access.writes:
                continue
            required_reads.append(
                (
                    provider_indexed.qualname,
                    provider_indexed.file_path,
                    member,
                    read.attr,
                    read.lineno,
                )
            )
    if not required_reads:
        return ()
    provided = _adopted_self_attribute_contract_provided_for_order(_snapshot, _class_nodes, _unscanned, _installed_cache, 
        new_order,
        adopter_symbol=adopter_symbol,
        excluded_on_adopter=excluded_on_adopter,
    )
    if provided is None:
        return ()
    adopter_is_abstract = _adopted_self_attribute_contract_is_abstract_class(_snapshot, _class_nodes, adopter_symbol, new_order)
    refusals: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for provider_qualname, provider_file, member, attr, lineno in required_reads:
        if attr in provided:
            continue
        if adopter_is_abstract and _adopted_self_attribute_contract_concrete_descendants_provide(_snapshot, _class_nodes, _unscanned, _installed_cache, 
            attr, adopter_symbol, overrides
        ):
            continue
        key = (provider_qualname, member, attr)
        if key in seen:
            continue
        seen.add(key)
        refusals.append(
            f"adopted `{provider_qualname}.{member}` reads `self.{attr}` "
            f"({provider_file}:{lineno}), which `{adopter_symbol}` does not "
            "declare or assign"
        )
    return tuple(refusals)

@dataclass(frozen=True, kw_only=True)
class AdoptMixinOperation(RepositorySourceReprovedOperation):
    """Add a shared mixin/capability base to multiple target classes, wire imports,
    drop or replace specified redundant overrides, and prune newly-unused imports atomically."""

    adopters: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget)
    )
    drop_members: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec(), default=()
    )
    replace_members: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec(), default=()
    )
    allow_dispatch_change_members: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec(), default=()
    )

    def current_source_authority_claims(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[AuthorityClaim, ...]:
        snapshot = context.execution_snapshot()
        self.source_edits_from_snapshot(snapshot)
        mixin_class = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        return (
            ast_target_authority_claim_from_target(
                mixin_class,
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )

    def _proved_placements(
        self,
        snapshot: CodemodSourceSnapshot,
        *,
        mixin_symbol: str,
        adopters: tuple[tuple[ResolvedClassTarget, str, frozenset[str]], ...],
        drop_members: frozenset[str],
        replaced_old_members: frozenset[str] = frozenset(),
    ) -> dict[str, type[MixinPlacement]]:
        """Each adopter's mixin placement: the first one under which C3 holds for
        the adopter and its descendants, every member the mixin's MRO declares
        still resolves where it did or is read only from each class's own
        namespace, and each dropped member resolves into the mixin's MRO."""

        verdicts = snapshot.class_overlap_verdicts
        family_index = snapshot.required_class_family_index
        mixin_order = verdicts.linearized(mixin_symbol)
        mixin_lineage = frozenset(mixin_order)
        resolver = MemberResolver(snapshot)
        _self_attr_contract__class_nodes: dict[str, ast.ClassDef] = {}
        _self_attr_contract__unscanned = CompactRepositoryPublicExposureIndex(())
        _self_attr_contract__installed_cache: dict[str, InstalledAncestry | None] = {}
        offered = resolver.offered_members(mixin_order)
        admitted_dispatch_changes = frozenset(self.allow_dispatch_change_members)
        unknown_admitted = sorted(admitted_dispatch_changes - offered)
        if unknown_admitted:
            raise NeedsInput(
                f"allow_dispatch_change_members names member(s) not offered by {mixin_symbol!r}: "
                + ", ".join(repr(name) for name in unknown_admitted),
                NeededInput.PROOF,
            )
        placements: dict[str, type[MixinPlacement]] = {}
        for adopter_class, adopter_symbol, own_members in adopters:
            kept_bases = tuple(
                base
                for base in verdicts.bases(adopter_symbol)
                if NativeMroBase.for_qualified_name(base) is not NativeMroBase.OBJECT
            )
            old_order = verdicts.linearized(adopter_symbol)
            descendant_symbols = tuple(sorted(family_index.descendant_symbols(adopter_symbol)))
            old_descendant_orders = tuple(
                verdicts.linearized(descendant) for descendant in descendant_symbols
            )
            _reads__lineage = (*mixin_order, *old_order)
            _reads__proofs: dict[str, tuple[MroResolvedMember, ...]] = {}
            _reads__resolving: dict[str, tuple[str, ...]] = {}
            refusals: list[str] = []
            dispatch_change_refused = False
            for placement in MixinPlacement.ordered():
                overrides = {
                    adopter_symbol: placement.placed(mixin_symbol, kept_bases)
                }
                try:
                    new_order = verdicts.linearized_with(adopter_symbol, overrides)
                    descendant_orders = tuple(
                        verdicts.linearized_with(descendant, overrides)
                        for descendant in descendant_symbols
                    )
                except (NeedsInput, ValueError) as refused:
                    refusals.append(f"{placement.label}: {refused}")
                    continue
                dropped_on_adopter = {adopter_symbol: drop_members | replaced_old_members}
                dc_violation = next(
                    (
                        violation
                        for order in (new_order, *descendant_orders)
                        if (
                            violation := dataclass_mro_inheritance_violation(
                                snapshot, order, dropped_by_symbol=dropped_on_adopter
                            )
                        )
                        is not None
                    ),
                    None,
                )
                if dc_violation is not None:
                    refusals.append(f"{placement.label}: {dc_violation}")
                    continue
                contract_violation = next(
                    (
                        violation
                        for before_order, after_order in zip(
                            (old_order, *old_descendant_orders),
                            (new_order, *descendant_orders),
                        )
                        if (
                            violation := dataclass_field_contract_violation(
                                snapshot,
                                before_order,
                                after_order,
                                dropped_by_symbol=dropped_on_adopter,
                            )
                        )
                        is not None
                    ),
                    None,
                )
                if contract_violation is not None:
                    refusals.append(f"{placement.label}: {contract_violation}")
                    continue
                kept_members = own_members - drop_members - replaced_old_members
                moved = tuple(
                    member
                    for member in sorted(offered | drop_members)
                    if not resolver.preserves(
                        member,
                        old_order=old_order,
                        new_order=new_order,
                        own_before=own_members,
                        own_after=kept_members,
                        dropped=member in drop_members,
                        mixin_lineage=mixin_lineage,
                    )
                )
                observed = tuple(
                    member
                    for member in moved
                    if member in drop_members
                    or (
                        member not in admitted_dispatch_changes
                        and _winner_reads_resolving(snapshot, adopter_class, _reads__lineage, _reads__proofs, _reads__resolving, member)
                    )
                )
                if observed:
                    dispatch_change_refused = True
                    refusals.append(
                        f"{placement.label}: changes which class answers "
                        + ", ".join(
                            _winner_reads_described(
                                snapshot,
                                adopter_class,
                                _reads__lineage,
                                _reads__proofs,
                                _reads__resolving,
                                member,
                                member in drop_members,
                                _owner_transition(
                                    resolver.answer(member, old_order, own_members),
                                    resolver.answer(member, new_order, kept_members),
                                ),
                            )
                            for member in observed
                        )
                    )
                    continue
                missing_attrs = _adopted_self_attribute_contract_missing_reads(snapshot, _self_attr_contract__class_nodes, _self_attr_contract__unscanned, _self_attr_contract__installed_cache, 
                    adopter_symbol=adopter_symbol,
                    old_order=old_order,
                    new_order=new_order,
                    overrides=overrides,
                    own_before=own_members,
                    own_after=kept_members,
                    excluded_on_adopter=drop_members | replaced_old_members,
                    offered=offered,
                    drop_members=drop_members,
                    mixin_lineage=mixin_lineage,
                    resolver=resolver,
                )
                if missing_attrs:
                    refusals.append(
                        f"{placement.label}: " + "; ".join(missing_attrs)
                    )
                    continue
                for member in moved:
                    if member in admitted_dispatch_changes:
                        CodemodProgress.phase(
                            f"{member!r} changes MRO winner on {adopter_symbol!r} "
                            f"({placement.label}) and was explicitly admitted via "
                            "allow_dispatch_change_members"
                        )
                        continue
                    CodemodProgress.phase(
                        f"{member!r} changes MRO winner on {adopter_symbol!r} "
                        f"({placement.label}), but every reader reads each class's "
                        "own __dict__ (not blocking): "
                        + (", ".join(_winner_reads_own_namespace(snapshot, adopter_class, _reads__lineage, _reads__proofs, member)) or "no reader")
                    )
                CodemodProgress.phase(
                    f"Selected {placement.label} placement for {adopter_symbol!r}; "
                    "source-C3 lookup candidates follow (an unreadable ancestor "
                    "may answer the name; native dispatch and intended winner unproved)"
                )
                for member in sorted(offered | drop_members):
                    before = resolver.answer(member, old_order, own_members)
                    after = resolver.answer(member, new_order, kept_members)
                    change = "unchanged" if before == after else "changed"
                    CodemodProgress.phase(
                        f"{adopter_symbol}.{member}: {before!r} -> {after!r} "
                        f"({change}; None means no indexed source candidate)"
                    )
                placements[adopter_symbol] = placement
                break
            else:
                boundary_note = (
                    " (AdoptMixinOperation preserves existing member dispatch by default; "
                    "if this dispatch change is an intentional feature change, pass "
                    "allow_dispatch_change_members=(...) "
                    "or edit the class directly)"
                    if dispatch_change_refused
                    else ""
                )
                raise NeedsInput(
                    f"Adopting {mixin_symbol!r} onto {adopter_symbol!r} has no "
                    "placement that keeps C3 and every member's owner: "
                    + "; ".join(refusals)
                    + boundary_note,
                    NeededInput.PROOF,
                )
        return placements

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        if not self.adopters:
            raise ValueError("AdoptMixinOperation requires at least one adopter target")
        mixin_class = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        mixin_symbol = mixin_class.required_symbol(snapshot)
        if "." in mixin_class.qualname:
            raise ValueError("Adopted mixin base class must be a top-level declaration")
        if mixin_symbol in BASES_READ_AT_CREATION:
            raise ValueError(
                f"Cannot adopt creation-time direct base {mixin_symbol!r}"
            )
        drop_member_names = tuple(dict.fromkeys(self.drop_members))
        drop_member_set = frozenset(drop_member_names)
        replace_pairs = _parse_replace_members(
            tuple(dict.fromkeys(self.replace_members)), drop_member_set
        )
        replaced_old_names = frozenset(old for old, _new in replace_pairs)
        for member_name in drop_member_names:
            if not _mixin_provides_member(
                snapshot, mixin_class, mixin_symbol, member_name
            ):
                raise ValueError(
                    f"Cannot drop member {member_name!r}: mixin {mixin_symbol!r} "
                    "does not declare or inherit it"
                )
        for old_name, new_name in replace_pairs:
            if not _mixin_provides_member(
                snapshot, mixin_class, mixin_symbol, new_name
            ):
                raise ValueError(
                    f"Cannot replace {old_name!r} with {new_name!r}: mixin "
                    f"{mixin_symbol!r} does not declare or inherit {new_name!r}"
                )

        family_index = snapshot.required_class_family_index
        mixin_ancestors = frozenset(family_index.ancestor_symbols(mixin_symbol))
        adopter_classes: list[tuple[ResolvedClassTarget, str, bool]] = []
        seen_adopter_symbols: set[str] = set()
        for adopter_target in self.adopters:
            adopter_class = ResolvedClassTarget.from_rewrite_target(
                snapshot, adopter_target
            )
            adopter_symbol = adopter_class.required_symbol(snapshot)
            if adopter_symbol in seen_adopter_symbols:
                continue
            seen_adopter_symbols.add(adopter_symbol)
            if adopter_symbol == mixin_symbol:
                raise ValueError(f"Cannot adopt {mixin_symbol!r} onto itself")
            if adopter_symbol in mixin_ancestors:
                raise ValueError(
                    f"Adopting {mixin_symbol!r} onto its ancestor {adopter_symbol!r} "
                    "would create an inheritance cycle"
                )
            already_inherits = mixin_symbol in family_index.ancestor_symbols(
                adopter_symbol
            )
            if not already_inherits and _declared_below(mixin_class, adopter_class):
                raise NeedsInput(
                    f"Cannot adopt {mixin_class.qualname!r} (line {mixin_class.node.lineno}) "
                    f"onto {adopter_class.qualname!r} (line {adopter_class.node.lineno}) "
                    f"in {adopter_class.file_path!r} because {mixin_class.name!r} is "
                    "declared below it",
                    NeededInput.SOURCE_CHANGE,
                )
            adopter_classes.append((adopter_class, adopter_symbol, already_inherits))

        placements = self._proved_placements(
            snapshot,
            mixin_symbol=mixin_symbol,
            adopters=tuple(
                (adopter, sym, _class_body_member_names(adopter.node))
                for adopter, sym, already in adopter_classes
                if not already
            ),
            drop_members=drop_member_set,
            replaced_old_members=replaced_old_names,
        )

        import_edits: list[NominalSourceEdit] = []
        header_edits: list[NominalSourceEdit] = []
        member_edits: list[NominalSourceEdit] = []
        wired_import_files: set[str] = set()
        removed_statements: list[tuple[str, ast.AST]] = []
        removed_statement_spans: dict[str, list[tuple[int, int]]] = {}
        removable_member_names = drop_member_set | replaced_old_names
        adopter_keys = frozenset(
            (adopter.file_path, adopter.qualname) for adopter, _, _ in adopter_classes
        )
        caller_spans: dict[tuple[str, int, int], str] = {}
        geometries: dict[str, SourceTextGeometry] = {}

        def _geometry(file_path: str) -> SourceTextGeometry:
            geom = geometries.get(file_path)
            if geom is None:
                geom = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
                geometries[file_path] = geom
            return geom

        if replace_pairs:
            RenamedMember.note_receiver_typing()
            for adopter_class, adopter_symbol, _already in adopter_classes:
                stmt_by_name = {
                    name: stmt
                    for stmt in adopter_class.node.body
                    if (name := _class_body_member_name_probe(stmt)) is not None
                }
                for old_name, new_name in replace_pairs:
                    declaration = stmt_by_name.get(old_name)
                    if not isinstance(
                        declaration,
                        (ast.FunctionDef, ast.AsyncFunctionDef, ast.AnnAssign, ast.Assign),
                    ):
                        continue
                    if new_name in stmt_by_name and new_name not in drop_member_set:
                        raise NeedsInput(
                            f"Cannot replace {adopter_symbol}.{old_name} with {new_name!r}: "
                            f"{adopter_class.qualname!r} already declares {new_name!r}",
                            NeededInput.SOURCE_CHANGE,
                        )
                    renamed = RenamedMember(
                        snapshot, adopter_class, declaration, old_name, new_name
                    )
                    unadopted = tuple(
                        f"{fp}:{body.name}"
                        for fp, body in renamed.declaring_bodies
                        if (fp, body.name) not in adopter_keys
                    )
                    if unadopted:
                        raise NeedsInput(
                            f"Replacing {adopter_symbol}.{old_name} -> {new_name!r} needs "
                            "every subclass declaring it in --targets: "
                            + ", ".join(unadopted),
                            NeededInput.SOURCE_CHANGE,
                        )
                    NeedsInput.every(
                        renamed.require_dispatch_inside_family,
                        renamed.require_no_name_strings,
                    )
                    try:
                        uses = renamed.answering_calls()
                    except ValueError as error:
                        raise NeedsInput(
                            f"Replacing {adopter_symbol}.{old_name} -> {new_name!r} needs {error}",
                            NeededInput.SOURCE_CHANGE,
                        ) from error
                    for use in uses:
                        end = _geometry(use.file_path).required_node_offsets(
                            use.attribute
                        )[1]
                        key = (use.file_path, end - len(old_name), end)
                        existing = caller_spans.get(key)
                        if existing is not None and existing != new_name:
                            raise NeedsInput(
                                f"Conflicting replacements at {use.file_path}:{key[1]}..{key[2]}: "
                                f"{existing!r} vs {new_name!r}",
                                NeededInput.SOURCE_CHANGE,
                            )
                        caller_spans[key] = new_name

        for adopter_class, adopter_symbol, already_inherits in adopter_classes:
            adopter_source = snapshot.sources_by_file_path[adopter_class.file_path]
            if not already_inherits:
                adopter_header = ClassHeaderSpanSourceAuthority(
                    adopter_class.node,
                    adopter_source,
                )
                if not adopter_header.can_rewrite:
                    raise ValueError(
                        f"Class header for {adopter_class.qualname!r} is not reconstructible"
                    )
                if adopter_class.file_path not in wired_import_files:
                    import_source = ClassAuthorityReferenceProof.from_context(
                        snapshot,
                        mixin_class,
                        adopter_class.file_path,
                    ).required_import_source(snapshot)
                    if (
                        import_source is not None
                        and snapshot.module_import_graph.import_would_create_cycle(
                            importing_file_path=adopter_class.file_path,
                            imported_file_path=mixin_class.file_path,
                        )
                    ):
                        raise ValueError(
                            f"Adopting {mixin_symbol!r} onto {adopter_symbol!r} would "
                            f"create a runtime import cycle between "
                            f"{adopter_class.file_path!r} and {mixin_class.file_path!r}"
                        )
                    if import_source is not None:
                        import_edits.extend(
                            self.required_import_mutations(
                                adopter_class.file_path,
                                import_source=import_source,
                                default_rationale=(
                                    f"Import adopted mixin {mixin_class.name!r}."
                                ),
                            )
                        )
                    wired_import_files.add(adopter_class.file_path)

                kept_base_items = tuple(
                    item
                    for item in adopter_header.base_items
                    if item not in _OBJECT_BASE_SPELLINGS
                )
                new_base_items = placements[adopter_symbol].placed(
                    mixin_class.name, kept_base_items
                )
                header_edits.extend(
                    adopter_header.source_edits(
                        adopter_header.with_base_items(new_base_items),
                        file_path=adopter_class.file_path,
                        rationale=self.rationale_text(
                            f"Adopt mixin {mixin_class.name!r} on {adopter_class.qualname!r}."
                        ),
                    )
                )

            if not removable_member_names:
                continue
            matched_stmts = tuple(
                stmt
                for stmt in adopter_class.node.body
                if _class_body_member_name_probe(stmt) in removable_member_names
            )
            if not matched_stmts:
                continue
            leaves_empty_body = len(matched_stmts) == len(adopter_class.node.body)
            geometry = _geometry(adopter_class.file_path)
            source_lines = tuple(adopter_source.splitlines(keepends=True))
            for idx, stmt in enumerate(matched_stmts):
                removed_statements.append((adopter_class.file_path, stmt))
                stmt_offsets = geometry.required_node_offsets(stmt)
                removed_statement_spans.setdefault(adopter_class.file_path, []).append(
                    stmt_offsets
                )
                member_name = _class_body_member_name_probe(stmt) or ""
                rationale = self.rationale_text(
                    f"Drop redundant {adopter_class.qualname}.{member_name} "
                    f"now inherited from {mixin_class.name!r}."
                )
                if leaves_empty_body and idx == 0:
                    span = geometry.node_line_span(SourceNodeSpan(stmt, Include))
                    indent = _statement_indent(source_lines, stmt)
                    member_edits.append(
                        SourceSpanEdit.from_replacement_lines(
                            file_path=adopter_class.file_path,
                            start_line=span.start_line,
                            end_line=span.end_line,
                            replacement_lines=(f"{indent}pass\n",),
                            rationale=rationale,
                        )
                    )
                else:
                    member_edits.append(
                        SourceSpanDeletion.for_statement_node(
                            file_path=adopter_class.file_path,
                            source=adopter_source,
                            statement=stmt,
                            rationale=rationale,
                        )
                    )

        caller_edits: list[NominalSourceEdit] = []
        if caller_spans:
            replacements_by_file: dict[str, list[SourceTextSpanReplacement]] = {}
            for (file_path, start, end), new_name in sorted(caller_spans.items()):
                if any(
                    rem_start <= start and end <= rem_end
                    for rem_start, rem_end in removed_statement_spans.get(file_path, ())
                ):
                    continue
                replacements_by_file.setdefault(file_path, []).append(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=start,
                        end_offset=end,
                        replacement_source=new_name,
                    )
                )
            replace_rationale = self.rationale_text(
                f"Rewrite callers to inherited member(s) on {mixin_class.name!r}."
            )
            for file_path, file_replacements in sorted(replacements_by_file.items()):
                caller_edits.extend(
                    _geometry(file_path).physical_edits(
                        file_path=file_path,
                        replacements=file_replacements,
                        rationale=replace_rationale,
                    )
                )

        import_cleanup_edits = prune_imports_for_removed_statements(
            snapshot,
            removed_statements,
            skip_files=frozenset((mixin_class.file_path,)),
            rationale_for_name=lambda bound_name: self.rationale_text(
                f"Remove unused import {bound_name!r} after adopting "
                f"{mixin_class.name!r} and dropping redundant overrides."
            ),
        )
        all_edits = (
            *import_edits,
            *header_edits,
            *member_edits,
            *caller_edits,
            *import_cleanup_edits,
        )
        if not all_edits:
            raise ValueError(
                f"All adopter targets already inherit {mixin_symbol!r} and have no "
                "matching members to drop"
            )
        return all_edits
