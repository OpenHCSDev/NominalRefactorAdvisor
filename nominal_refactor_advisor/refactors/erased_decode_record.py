"""Behaviour-preserving typing fold for single-site erased decode records (BOUND-1 / IDEN-3).

An erased decode record is a module-private `@dataclass` whose every field is
typed `object` or `Any` and which is constructed at one call site from literal
key reads on one mapping.  When the sole consumer unconditionally coerces every
field through a typed single-argument decoder in the straight-line prefix
immediately after construction (without escaping the record or reordering
side-effecting calls or `KeyError`-raising subscripts), this operation moves
each coercion onto the construction boundary and replaces the erased `object`
annotations with the proved concrete types.  When a `DeclaredFamily` decoder
exists for the mapping's tag comparisons, its members' `_decode` methods are
also checked for absent-key `KeyError` divergence and reported as an explicit
`NeededInput.PROOF` obstruction.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.ast_tools import ParsedModule, is_docstring_statement
from nominal_refactor_advisor.class_index import CompactIndexedClass
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import (
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.declared_family import DECLARED_NAME
from nominal_refactor_advisor.lexical_bindings import (
    AsyncCompoundStatementVisitor,
    FunctionArgumentSource,
    ImportBoundNameProjection,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.observation_families import TypeArgumentResolver
from nominal_refactor_advisor.refactor_concepts import ErasedDecodeRecordConcept
from nominal_refactor_advisor.refactors.finding_recipes import (
    SingleEvidenceSiteFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.restated_fact_observations import ErasedRecordSiteFamily
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.value_expression import CompactValueExpression

_BUILTIN_SINGLE_ARG_DECODERS: Mapping[str, str] = {
    "str": "str",
    "int": "int",
    "float": "float",
    "bool": "bool",
    "bytes": "bytes",
}

_PURE_BUILTIN_CALLS: frozenset[str] = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "bytes",
        "dict",
        "float",
        "frozenset",
        "int",
        "len",
        "list",
        "max",
        "min",
        "round",
        "set",
        "str",
        "sum",
        "tuple",
    }
)

_TOTAL_SINGLE_ARG_DECODERS: frozenset[str] = frozenset({"str", "bool"})
_ERASED_TYPE_NAMES: frozenset[str] = frozenset({"object", "Any", "None"})


@dataclass(frozen=True)
class _CoercedFieldPlan:
    """One proved single-use field coercion foldable onto record construction."""

    field_name: str
    type_source: str
    decoder_name: str
    call_node: ast.Call
    attr_node: ast.Attribute
    or_default_source: str = ""

    def wrap_raw_expression(self, raw_source: str) -> str:
        if self.or_default_source:
            return f"{self.decoder_name}({raw_source} or {self.or_default_source})"
        return f"{self.decoder_name}({raw_source})"


class _RecordVariableAudit(AsyncCompoundStatementVisitor):
    """Verify every occurrence of `var_name` inside one function body.

    Proves that `var_name` is assigned once (at `assign_stmt`), never
    reassigned or deleted, never captured by a nested scope, and only ever read
    through `var_name.<field>` where `<field>` is a declared record field.
    """

    def __init__(
        self,
        var_name: str,
        assign_stmt: ast.Assign,
        field_names: frozenset[str],
    ) -> None:
        self._var_name = var_name
        self._assign_stmt = assign_stmt
        self._field_names = field_names
        self._in_nested_scope = False
        self.attr_reads_by_field: dict[str, list[ast.Attribute]] = {
            name: [] for name in field_names
        }
        self.escape_reason: str = ""

    @classmethod
    def audit(
        cls,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        var_name: str,
        assign_stmt: ast.Assign,
        field_names: frozenset[str],
    ) -> _RecordVariableAudit:
        visitor = cls(var_name, assign_stmt, field_names)
        for stmt in fn.body:
            visitor.visit(stmt)
        return visitor

    def _fail(self, reason: str) -> None:
        if not self.escape_reason:
            self.escape_reason = reason

    def visit_Assign(self, node: ast.Assign) -> None:
        if node is self._assign_stmt:
            self.visit(node.value)
            return
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        match node:
            case ast.Attribute(
                value=ast.Name(id=name, ctx=ast.Load()),
                attr=attr,
                ctx=ast.Load(),
            ) if name == self._var_name:
                if self._in_nested_scope:
                    self._fail(f"`{self._var_name}.{attr}` is captured by a nested scope")
                elif attr not in self._field_names:
                    self._fail(f"`{self._var_name}.{attr}` reads a non-field attribute")
                else:
                    self.attr_reads_by_field[attr].append(node)
                return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id != self._var_name:
            return
        if self._in_nested_scope:
            self._fail(f"`{self._var_name}` is referenced inside a nested scope")
        elif isinstance(node.ctx, ast.Load):
            self._fail(f"`{self._var_name}` escapes as a whole record value")
        else:
            self._fail(f"`{self._var_name}` is mutated or deleted after construction")

    def _visit_nested(self, node: ast.AST) -> None:
        previous = self._in_nested_scope
        self._in_nested_scope = True
        self.generic_visit(node)
        self._in_nested_scope = previous

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        self._visit_nested(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for expr in (*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)):
            self.visit(expr)
        self._visit_nested(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._visit_nested(node)


class _PurePrefixExpressionVisitor(ast.NodeVisitor):
    """Check whether an expression has no unproved side effects before folded coercions."""

    def __init__(
        self,
        folded_call_ids: frozenset[int],
        *,
        allow_outer_call_id: int = -1,
    ) -> None:
        self._folded_call_ids = folded_call_ids
        self._allow_outer_call_id = allow_outer_call_id
        self.is_pure = True

    @classmethod
    def check(
        cls,
        expr: ast.expr,
        folded_call_ids: frozenset[int],
        *,
        allow_outer_call_id: int = -1,
    ) -> bool:
        visitor = cls(folded_call_ids, allow_outer_call_id=allow_outer_call_id)
        visitor.visit(expr)
        return visitor.is_pure

    def visit_Call(self, node: ast.Call) -> None:
        if id(node) in self._folded_call_ids:
            return
        if id(node) == self._allow_outer_call_id:
            for arg in node.args:
                self.visit(arg)
            for kw in node.keywords:
                self.visit(kw.value)
            return
        match node.func:
            case ast.Name(id=name) if name in _PURE_BUILTIN_CALLS:
                for arg in node.args:
                    self.visit(arg)
                for kw in node.keywords:
                    self.visit(kw.value)
                return
        self.is_pure = False

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.is_pure = False

    def visit_Await(self, node: ast.Await) -> None:
        self.is_pure = False

    def visit_Yield(self, node: ast.Yield) -> None:
        self.is_pure = False

    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:
        self.is_pure = False


class _CoercionCallCollector(ast.NodeVisitor):
    """Collect single-argument typed decoder calls over `var_name.<field>` in source order."""

    def __init__(
        self,
        var_name: str,
        field_names: frozenset[str],
        decoder_types: Mapping[str, str],
    ) -> None:
        self._var_name = var_name
        self._field_names = field_names
        self._decoder_types = decoder_types
        self.plans: list[_CoercedFieldPlan] = []

    @classmethod
    def collect(
        cls,
        expr: ast.AST,
        var_name: str,
        field_names: frozenset[str],
        decoder_types: Mapping[str, str],
    ) -> tuple[_CoercedFieldPlan, ...]:
        visitor = cls(var_name, field_names, decoder_types)
        visitor.visit(expr)
        return tuple(visitor.plans)

    def visit_Call(self, node: ast.Call) -> None:
        match node:
            case ast.Call(
                func=ast.Name(id=decoder_name),
                args=[arg],
                keywords=[],
            ) if decoder_name in self._decoder_types:
                plan = self._match_coercion(node, decoder_name, arg)
                if plan is not None:
                    self.plans.append(plan)
                    return
        self.generic_visit(node)

    def _match_coercion(
        self,
        call_node: ast.Call,
        decoder_name: str,
        arg: ast.expr,
    ) -> _CoercedFieldPlan | None:
        match arg:
            case ast.Attribute(
                value=ast.Name(id=name, ctx=ast.Load()),
                attr=field_name,
            ) if name == self._var_name and field_name in self._field_names:
                return _CoercedFieldPlan(
                    field_name=field_name,
                    type_source=self._decoder_types[decoder_name],
                    decoder_name=decoder_name,
                    call_node=call_node,
                    attr_node=arg,
                )
            case ast.BoolOp(
                op=ast.Or(),
                values=[
                    ast.Attribute(
                        value=ast.Name(id=name, ctx=ast.Load()),
                        attr=field_name,
                    ) as attr_node,
                    ast.Constant() as default_const,
                ],
            ) if (
                name == self._var_name
                and field_name in self._field_names
                and decoder_name in _BUILTIN_SINGLE_ARG_DECODERS
            ):
                return _CoercedFieldPlan(
                    field_name=field_name,
                    type_source=self._decoder_types[decoder_name],
                    decoder_name=decoder_name,
                    call_node=call_node,
                    attr_node=attr_node,
                    or_default_source=ast.unparse(default_const),
                )
        return None


def _typed_decoders_for_module(parsed: ParsedModule) -> dict[str, str]:
    """Single-argument typed decoders bound at top level of `parsed`."""

    decoders: dict[str, str] = dict(_BUILTIN_SINGLE_ARG_DECODERS)
    for stmt in parsed.module.body:
        match stmt:
            case ast.ImportFrom(module="pathlib", level=0, names=aliases):
                for alias in aliases:
                    if alias.name == "Path":
                        bound = ImportBoundNameProjection(stmt).alias_bound_name(alias)
                        decoders[bound] = bound
            case ast.FunctionDef(name=fn_name, args=args, returns=ast.expr() as returns):
                params = FunctionArgumentSource.from_arguments(args)
                if len(params) != 1:
                    continue
                only_param = params[0]
                if not only_param.kind.accepts_positional or only_param.kind.variadic:
                    continue
                return_source = ast.unparse(returns)
                if return_source not in _ERASED_TYPE_NAMES:
                    decoders[fn_name] = return_source
    return decoders


def _statement_blocks_of(container: ast.AST) -> tuple[list[ast.stmt], ...]:
    """Return every statement block owned by `container` without attribute probing."""

    match container:
        case ast.FunctionDef(body=body) | ast.AsyncFunctionDef(body=body) | ast.ClassDef(
            body=body
        ) | ast.With(body=body) | ast.AsyncWith(body=body) | ast.ExceptHandler(
            body=body
        ) | ast.match_case(body=body):
            return (body,)
        case ast.If(body=body, orelse=orelse) | ast.For(body=body, orelse=orelse) | ast.AsyncFor(
            body=body, orelse=orelse
        ) | ast.While(body=body, orelse=orelse):
            return (body, orelse)
        case ast.Try(body=body, orelse=orelse, finalbody=finalbody) | ast.TryStar(
            body=body, orelse=orelse, finalbody=finalbody
        ):
            return (body, orelse, finalbody)
    return ()


def _locate_sole_construction(
    parsed: ParsedModule,
    class_name: str,
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, list[ast.stmt], int, ast.Assign, ast.Call]:
    """Return `(enclosing_fn, block, stmt_index, assign_stmt, call_node)` for the one construction."""

    index = parsed.syntax_index
    calls: list[tuple[int, ast.Call]] = []
    for node_index, call in index.indexed_nodes_of_type(ast.Call):
        match call.func:
            case ast.Name(id=name) if name == class_name:
                calls.append((node_index, call))
    if len(calls) != 1:
        raise NeedsInput(
            f"`{class_name}` has {len(calls)} construction site(s); expected exactly 1",
            NeededInput.PROOF,
        )
    node_index, call_node = calls[0]
    ancestors = index.ancestor_nodes(node_index)
    if not ancestors or not isinstance(ancestors[-1], ast.Assign):
        raise NeedsInput(
            f"`{class_name}` construction is not a simple local assignment",
            NeededInput.PROOF,
        )
    assign_stmt = ancestors[-1]
    if len(assign_stmt.targets) != 1 or not isinstance(assign_stmt.targets[0], ast.Name):
        raise NeedsInput(
            f"`{class_name}` construction must bind one simple local name",
            NeededInput.PROOF,
        )
    enclosing_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for ancestor in reversed(ancestors[:-1]):
        match ancestor:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                enclosing_fn = ancestor
                break
    if enclosing_fn is None:
        raise NeedsInput(
            f"`{class_name}` is not constructed inside a function body",
            NeededInput.PROOF,
        )
    for block in _statement_blocks_of(ancestors[-2]):
        for idx, stmt in enumerate(block):
            if stmt is assign_stmt:
                return enclosing_fn, block, idx, assign_stmt, call_node
    raise NeedsInput(
        f"`{class_name}` construction statement was not located in an enclosing block",
        NeededInput.PROOF,
    )


def _family_decoder_absent_key_obstruction(
    snapshot: CodemodSourceSnapshot,
    parsed: ParsedModule,
    class_name: str,
    call_node: ast.Call,
    field_names: frozenset[str],
) -> str:
    """When `parsed` compares against a `DeclaredFamily`'s `declared_name` and the erased
    record carries a tag key, check whether that family's `_decode` methods raise `KeyError`
    on keys the erased record read via `.get()`."""

    if not (field_names & {"type", "kind"}):
        return ""
    uses_get = any(
        isinstance(kw.value, ast.Call)
        and isinstance(kw.value.func, ast.Attribute)
        and kw.value.func.attr == "get"
        for kw in call_node.keywords
    )
    if not uses_get:
        return ""
    resolver = TypeArgumentResolver(parsed)
    index = parsed.syntax_index
    compared_symbols: set[str] = set()
    for node_index, attr in index.indexed_nodes_of_type(ast.Attribute):
        if attr.attr != DECLARED_NAME:
            continue
        ancestors = index.ancestor_nodes(node_index)
        names = resolver.qualified_names(attr.value, resolver.scope_at(ancestors))
        if names and len(names) == 1:
            compared_symbols.add(names[0])
    if not compared_symbols:
        return ""
    class_index = snapshot.compact_class_index
    families = {
        ancestor
        for sym in compared_symbols
        for ancestor in class_index.ancestor_symbols(sym)
        if ancestor in class_index.classes_by_symbol
        and class_index.classes_by_symbol[ancestor].is_abstract
    }
    for family_sym in sorted(families):
        for member_sym in sorted(class_index.descendant_symbols(family_sym)):
            member_cls = class_index.classes_by_symbol.get(member_sym)
            if member_cls is None:
                continue
            member_node = ResolvedClassTarget.from_rewrite_target(
                snapshot,
                SourceRewriteTarget(
                    file_path=member_cls.file_path,
                    qualname=member_cls.qualname,
                ),
            ).node
            for stmt in member_node.body:
                if (
                    isinstance(stmt, ast.FunctionDef)
                    and stmt.name == "_decode"
                    and len(stmt.args.args) >= 2
                ):
                    raw_param = stmt.args.args[1].arg
                    for sub in ast.walk(stmt):
                        match sub:
                            case ast.Subscript(
                                value=ast.Name(id=target_name),
                                slice=key_expr,
                            ) if target_name == raw_param:
                                key = CompactValueExpression.project(key_expr).constant_string
                                if key is not None:
                                    return (
                                        f"decoding through `{family_sym}` changes absent-key behaviour: "
                                        f"`{member_cls.simple_name}._decode` subscripts `{raw_param}[{key!r}]` "
                                        f"while `{class_name}` reads via `.get()`"
                                    )
    return ""


def _non_pure_outer_call_id(expr: ast.expr, folded_ids: frozenset[int]) -> int:
    """Return `id(expr)` if `expr` is an outer non-folded, non-pure call, else `-1`."""

    if not isinstance(expr, ast.Call) or id(expr) in folded_ids:
        return -1
    match expr.func:
        case ast.Name(id=name) if name in _PURE_BUILTIN_CALLS:
            return -1
    return id(expr)


def _collect_straight_line_coercions(
    block: list[ast.stmt],
    start_index: int,
    var_name: str,
    field_names: frozenset[str],
    decoder_types: Mapping[str, str],
    attr_reads_by_field: Mapping[str, list[ast.Attribute]],
) -> tuple[_CoercedFieldPlan, ...]:
    """Collect single-use field coercions from the straight-line prefix after construction."""

    collected: list[_CoercedFieldPlan] = []
    seen_fields: set[str] = set()
    for stmt in block[start_index + 1 :]:
        match stmt:
            case ast.Assign(targets=[ast.Name()], value=val) | ast.AnnAssign(
                target=ast.Name(), value=ast.expr() as val
            ):
                stmt_plans = _CoercionCallCollector.collect(
                    val, var_name, field_names, decoder_types
                )
                folded_ids = frozenset(id(plan.call_node) for plan in stmt_plans)
                allow_outer = _non_pure_outer_call_id(val, folded_ids)
                if not _PurePrefixExpressionVisitor.check(
                    val,
                    folded_ids,
                    allow_outer_call_id=allow_outer,
                ):
                    break
                for plan in stmt_plans:
                    if (
                        plan.field_name not in seen_fields
                        and len(attr_reads_by_field[plan.field_name]) == 1
                    ):
                        seen_fields.add(plan.field_name)
                        collected.append(plan)
                if allow_outer >= 0:
                    # An unproved outer constructor call runs after its args, so stop after it.
                    break
            case ast.Return(value=ast.expr() as val) | ast.Expr(
                value=ast.Yield(value=ast.expr() as val)
            ):
                stmt_plans = _CoercionCallCollector.collect(
                    val, var_name, field_names, decoder_types
                )
                folded_ids = frozenset(id(plan.call_node) for plan in stmt_plans)
                allow_outer = _non_pure_outer_call_id(val, folded_ids)
                if _PurePrefixExpressionVisitor.check(
                    val,
                    folded_ids,
                    allow_outer_call_id=allow_outer,
                ):
                    for plan in stmt_plans:
                        if (
                            plan.field_name not in seen_fields
                            and len(attr_reads_by_field[plan.field_name]) == 1
                        ):
                            seen_fields.add(plan.field_name)
                            collected.append(plan)
                break
            case _:
                break
    return tuple(collected)


def _matching_existing_dataclasses(
    snapshot: CodemodSourceSnapshot,
    erased_symbol: str,
    field_names: frozenset[str],
) -> tuple[CompactIndexedClass, ...]:
    """Find non-private scanned `@dataclass` records declaring the exact same fields."""

    if len(field_names) < 2:
        return ()
    index = snapshot.compact_class_index
    matches: list[CompactIndexedClass] = []
    for symbol, indexed in index.classes_by_symbol.items():
        if symbol == erased_symbol or indexed.qualname.rsplit(".", 1)[-1].startswith("_"):
            continue
        if not indexed.dataclass_declaration.generates_construction:
            continue
        declared_fields: set[str] = set(indexed.own_dataclass_field_names or ())
        for ancestor_sym in index.ancestor_symbols(symbol):
            ancestor = index.classes_by_symbol.get(ancestor_sym)
            if ancestor is not None and ancestor.own_dataclass_field_names:
                declared_fields.update(ancestor.own_dataclass_field_names)
        if frozenset(declared_fields) == field_names:
            matches.append(indexed)
    matches.sort(key=lambda item: (item.file_path, item.line, item.symbol))
    return tuple(matches)


def _check_evaluation_order_safety(
    call_node: ast.Call,
    ordered_plans: Sequence[_CoercedFieldPlan],
) -> None:
    """Ensure hoisting coercions into `call_node` preserves `KeyError` vs coercion order.

    If any raw mapping read is a subscript `m[k]` (which can raise `KeyError`),
    a non-total coercion (like `int(...)` or `text(...)`) must not run *before*
    a later subscript `m[k]` that originally ran during `_Record(...)`.
    """

    kw_by_name = {kw.arg: kw.value for kw in call_node.keywords if kw.arg}
    saw_non_total_coercion = False
    for plan in ordered_plans:
        raw_expr = kw_by_name[plan.field_name]
        if isinstance(raw_expr, ast.Subscript) and saw_non_total_coercion:
            raise NeedsInput(
                f"hoisting coercion `{plan.decoder_name}` before subscript read `{ast.unparse(raw_expr)}` "
                "could change exception ordering on missing keys",
                NeededInput.PROOF,
            )
        if plan.decoder_name not in _TOTAL_SINGLE_ARG_DECODERS:
            saw_non_total_coercion = True


@dataclass(frozen=True, kw_only=True)
class TypeErasedDecodeRecordOperation(RepositorySourceReprovedOperation):
    """Fold proved straight-line consumer coercions onto an erased decode record.

    Replaces every erased `object`/`Any` field annotation on the private
    `@dataclass` with its proved concrete consumer type, wraps each sole-site
    mapping read in its decoder in exact consumer evaluation order, and reads
    the already-typed field at each consumer site.
    """

    operation_key_value: ClassVar[str] = "type_erased_decode_record"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        resolved = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        source_path = resolved.file_path
        cls_node = resolved.node
        parsed = snapshot.parsed_module_for_source_path(source_path)

        if not ErasedRecordSiteFamily.is_erased_record(cls_node):
            raise NeedsInput(
                f"`{cls_node.name}` is not an erased private decode dataclass",
                NeededInput.PROOF,
            )
        if cls_node.bases:
            raise NeedsInput(
                f"`{cls_node.name}` declares base classes; typing fold requires a standalone record",
                NeededInput.PROOF,
            )
        field_stmts: list[ast.AnnAssign] = []
        for stmt in cls_node.body:
            if is_docstring_statement(stmt):
                continue
            match stmt:
                case ast.AnnAssign(target=ast.Name()):
                    field_stmts.append(stmt)
                case _:
                    raise NeedsInput(
                        f"`{cls_node.name}` declares non-field body statement(s) that need manual typing",
                        NeededInput.PROOF,
                    )
        if not field_stmts:
            raise NeedsInput(
                f"`{cls_node.name}` declares no annotated fields",
                NeededInput.PROOF,
            )
        field_names = frozenset(
            stmt.target.id for stmt in field_stmts if isinstance(stmt.target, ast.Name)
        )
        erased_symbol = resolved.required_symbol(snapshot)
        existing_matches = _matching_existing_dataclasses(
            snapshot, erased_symbol, field_names
        )
        if existing_matches:
            listed = ", ".join(
                f"`{match.qualname}` ({match.file_path}:{match.line})"
                for match in existing_matches[:4]
            )
            fields_text = ", ".join(sorted(field_names))
            raise NeedsInput(
                f"erased record `{cls_node.name}` duplicates the exact field set "
                f"({fields_text}) of existing dataclass(es) {listed}; decode directly "
                f"into the existing domain dataclass and delete `{cls_node.name}` "
                "instead of typing a site-local copy in place",
                NeededInput.OWNER_PICK,
            )

        enclosing_fn, block, stmt_idx, assign_stmt, call_node = _locate_sole_construction(
            parsed, cls_node.name
        )
        if ErasedRecordSiteFamily.read_keys(call_node) is None:
            raise NeedsInput(
                f"`{cls_node.name}` construction does not read literal keys from one mapping",
                NeededInput.PROOF,
            )
        kw_by_name = {kw.arg: kw.value for kw in call_node.keywords if kw.arg}
        if frozenset(kw_by_name) != field_names:
            raise NeedsInput(
                f"`{cls_node.name}` construction keywords do not match every declared field",
                NeededInput.PROOF,
            )
        target_name_node = assign_stmt.targets[0]
        if not isinstance(target_name_node, ast.Name):
            raise NeedsInput(
                f"`{cls_node.name}` construction target is not a simple local name",
                NeededInput.PROOF,
            )
        var_name = target_name_node.id

        audit = _RecordVariableAudit.audit(enclosing_fn, var_name, assign_stmt, field_names)
        family_obstruction = _family_decoder_absent_key_obstruction(
            snapshot, parsed, cls_node.name, call_node, field_names
        )
        if audit.escape_reason:
            detail = audit.escape_reason
            if family_obstruction:
                detail = f"{detail}; {family_obstruction}"
            raise NeedsInput(detail, NeededInput.PROOF)

        decoder_types = _typed_decoders_for_module(parsed)
        plans = _collect_straight_line_coercions(
            block,
            stmt_idx,
            var_name,
            field_names,
            decoder_types,
            audit.attr_reads_by_field,
        )
        plans_by_field = {plan.field_name: plan for plan in plans}
        unproved = sorted(field_names - plans_by_field.keys())
        if unproved:
            detail = (
                f"`{cls_node.name}` has unproved field(s) {', '.join(unproved)} "
                "(no unconditional straight-line typed coercion covering every field)"
            )
            if family_obstruction:
                detail = f"{detail}; {family_obstruction}"
            raise NeedsInput(detail, NeededInput.PROOF)

        _check_evaluation_order_safety(call_node, plans)

        source_text = snapshot.sources_by_file_path[source_path]
        geometry = SourceTextGeometry(source_text)
        replacements: list[SourceTextSpanReplacement] = []

        # 1. Replace every erased field declaration with its proved concrete type.
        for stmt in field_stmts:
            if not isinstance(stmt.target, ast.Name):
                continue
            plan = plans_by_field[stmt.target.id]
            start, end = geometry.required_node_offsets(stmt)
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start,
                    end_offset=end,
                    replacement_source=f"{plan.field_name}: {plan.type_source}",
                )
            )

        # 2. Rewrite the sole construction in exact consumer evaluation order.
        call_start, call_end = geometry.required_node_offsets(call_node)
        line_start = source_text.rfind("\n", 0, call_start) + 1
        call_indent = " " * (len(source_text[line_start:call_start]) - len(source_text[line_start:call_start].lstrip(" ")))
        kw_indent = f"{call_indent}    "
        rendered_keywords = "\n".join(
            f"{kw_indent}{plan.field_name}={plan.wrap_raw_expression(source_text[raw_start:raw_end])},"
            for plan in plans
            for raw_start, raw_end in (
                geometry.required_node_offsets(kw_by_name[plan.field_name]),
            )
        )
        replacements.append(
            SourceTextSpanReplacement.from_offsets(
                start_offset=call_start,
                end_offset=call_end,
                replacement_source=f"{cls_node.name}(\n{rendered_keywords}\n{call_indent})",
            )
        )

        # 3. Replace each folded consumer coercion call `D(var.f)` with `var.f`.
        for plan in plans:
            c_start, c_end = geometry.required_node_offsets(plan.call_node)
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=c_start,
                    end_offset=c_end,
                    replacement_source=f"{var_name}.{plan.field_name}",
                )
            )

        rationale = self.rationale_text(
            f"Fold proved consumer coercions onto `{cls_node.name}` and type all {len(plans)} field(s) concretely."
        )
        return (
            geometry.nominal_edit(
                file_path=source_path,
                replacements=tuple(replacements),
                rationale=rationale,
            ),
        )


class ErasedDecodeRecordFindingRecipeSynthesizer(
    SingleEvidenceSiteFindingRecipeSynthesizer,
    ErasedDecodeRecordConcept,
):
    """Offer `type_erased_decode_record` when every field's consumer coercion is provably
    behaviour-preserving."""

    missing_context_reason: ClassVar[str] = (
        "typing an erased decode record needs source context and the record location"
    )

    def _recipe_for_evidence_site(
        self,
        finding: RefactorFinding,
        site: SourceLocation,
        snapshot: CodemodSourceSnapshot,
    ) -> RefactorRecipe:
        operation = TypeErasedDecodeRecordOperation(
            target=SourceRewriteTarget(
                file_path=site.file_path,
                qualname=site.symbol,
            ),
        )
        return RefactorRecipe(
            recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
            reason=(
                f"Fold proved straight-line consumer coercions onto `{site.symbol}` "
                "and replace its erased `object` annotations with concrete types."
            ),
        ).with_proved_operation(operation, snapshot)


__all__ = (
    "ErasedDecodeRecordFindingRecipeSynthesizer",
    "TypeErasedDecodeRecordOperation",
)
