"""Push external enum switches (`if`/`elif`/`match`/dict facades) onto the `Enum` owner (IMPL-2).

`PushEnumSwitchToOwnerOperation` (`push-enum-switch`, paired with `external_enum_case_recovery`
and `enum_keyed_derived_map_facade`): takes an external `if`/`elif`/`else` chain, consecutive
early-return `if` chain, `match`/`case` statement, inline ternary/predicate, or enum-keyed
constant dict lookup table switching on members of a closed `Enum` `E`, synthesizes a
`@property` or instance method directly on `E`, rewrites the external switch/lookups to call
`subject.<method>(...)`, and deletes any newly-dead dict lookup table with zero shims.
"""

from __future__ import annotations

from abc import ABC
import ast
import builtins
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import re
from typing import ClassVar

from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.ast_tools import NonNestedScopeVisitor, ParsedModule
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceInsertion,
    SourceInsertionLayer,
    SourceSpanEdit,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _CollapseAstProbe,
    _TopLevelBindingsCollector,
    _append_import_lines_edit,
    _bindings_for_parsed_module,
    _class_line_bounds,
    _declared_member_names,
)
from nominal_refactor_advisor.refactors.collapse_protocol import _AllExportFinder
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.horizontal_collapse import (
    _TextSpanEdit,
    _active_targets_in_module,
    _coalesce_line_span_edits,
)

_ENUM_BASE_NAMES: frozenset[str] = frozenset(
    {"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag", "ReprEnum"}
)
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_CAMEL_TO_SNAKE_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INDENT = "    "
_DICT_WRAPPER_CALL_NAMES: frozenset[str] = frozenset({"MappingProxyType", "dict"})
_CONTAINER_CALL_NAMES: frozenset[str] = frozenset({"frozenset", "set", "tuple"})
_MAPPING_WRAPPER_NAMES: frozenset[str] = frozenset({"ClassVar"})
_MAPPING_TYPE_NAMES: frozenset[str] = frozenset(
    {"dict", "Mapping", "MutableMapping", "MappingProxyType"}
)


class _CompareOpKind(Enum):
    """Nominal classification of AST comparison and boolean operators."""

    UNKNOWN = 0
    EQ = 1
    NEQ = 2
    IN = 3
    NOT_IN = 4
    OR = 5
    AND = 6

    @property
    def is_equality(self) -> bool:
        return self in {_CompareOpKind.EQ, _CompareOpKind.NEQ}

    @property
    def is_membership(self) -> bool:
        return self in {_CompareOpKind.IN, _CompareOpKind.NOT_IN}

    @property
    def is_negated(self) -> bool:
        return self in {_CompareOpKind.NEQ, _CompareOpKind.NOT_IN}


@dataclass(frozen=True, slots=True)
class _SwitchMode(ABC):
    """Normalized form of a pushable external enum switch."""

    label: ClassVar[str] = ""

    def matches(self, other: _SwitchMode) -> bool:
        return self == other

    def require_resolved(self, *, kind_label: str, line: int) -> None:
        return None

    def accepts_assign_target(self, expected_target: str, candidate_target: str) -> bool:
        return True

    def default_return_annotation(self, fn_return_ann: str) -> str:
        return ""

    def raw_method_stem(self, spec: _EnumSwitchSpec) -> str:
        return spec.enclosing_fn_name.lstrip("_")

    def estimated_net_loc(self, span: int) -> int:
        return -max(span - 1, 2)

    def accepts_lead(
        self,
        spec: _EnumSwitchSpec,
        tree: ast.Module,
        valid_members: frozenset[str],
    ) -> bool:
        return (spec.end_line - spec.start_line + 1) >= 2

    def fold_consecutive_returns(
        self,
        *,
        has_orelse_default: bool,
        body: list[ast.stmt],
        start_idx: int,
        end_idx: int,
        subject: str,
        enum_local_name: str,
        valid_members: frozenset[str],
        arms: list[_EnumSwitchArm],
        default_expr: ast.expr | None,
        default_raise: ast.Raise | None,
    ) -> tuple[int, ast.expr | None, ast.Raise | None]:
        return (end_idx, default_expr, default_raise)

    def render_consumer_statement(
        self,
        *,
        indent: str,
        subject_expr: str,
        assign_target: str,
        call_suffix: str,
    ) -> str:
        return f"{indent}{assign_target} = {subject_expr}{call_suffix}\n"

    def build_consumer_edits(
        self,
        *,
        snapshot: CodemodSourceSnapshot,
        consumer_parsed: ParsedModule,
        consumer_tree: ast.Module,
        spec: _EnumSwitchSpec,
        valid_members: frozenset[str],
        method_name: str,
        captured_params: Sequence[str],
        rationale: str,
    ) -> list[NominalSourceEdit]:
        call_suffix = (
            f".{method_name}"
            if not captured_params
            else f".{method_name}({', '.join(captured_params)})"
        )
        replacement_stmt = self.render_consumer_statement(
            indent=spec.indent,
            subject_expr=spec.subject_expr,
            assign_target=spec.assign_target,
            call_suffix=call_suffix,
        )
        return [
            SourceSpanEdit.from_replacement_lines(
                file_path=consumer_parsed.file_path,
                start_line=spec.start_line,
                end_line=spec.end_line,
                replacement_lines=(replacement_stmt,),
                rationale=rationale,
            )
        ]


@dataclass(frozen=True, slots=True)
class _UnresolvedSwitchMode(_SwitchMode):
    """Sentinel before the first value-producing arm fixes the switch mode."""

    def matches(self, other: _SwitchMode) -> bool:
        return True

    def require_resolved(self, *, kind_label: str, line: int) -> None:
        raise NeedsInput(
            f"`{kind_label}` at line {line} has no pushable value arms.",
            NeededInput.SOURCE_CHANGE,
        )


@dataclass(frozen=True, slots=True)
class _ReturnSwitchMode(_SwitchMode):
    """Switch whose arms return a derived value."""

    label: ClassVar[str] = "return"

    def default_return_annotation(self, fn_return_ann: str) -> str:
        return fn_return_ann

    def fold_consecutive_returns(
        self,
        *,
        has_orelse_default: bool,
        body: list[ast.stmt],
        start_idx: int,
        end_idx: int,
        subject: str,
        enum_local_name: str,
        valid_members: frozenset[str],
        arms: list[_EnumSwitchArm],
        default_expr: ast.expr | None,
        default_raise: ast.Raise | None,
    ) -> tuple[int, ast.expr | None, ast.Raise | None]:
        if has_orelse_default:
            return (end_idx, default_expr, default_raise)
        return _fold_consecutive_early_returns(
            body=body,
            start_idx=start_idx,
            subject=subject,
            enum_local_name=enum_local_name,
            valid_members=valid_members,
            arms=arms,
        )

    def render_consumer_statement(
        self,
        *,
        indent: str,
        subject_expr: str,
        assign_target: str,
        call_suffix: str,
    ) -> str:
        return f"{indent}return {subject_expr}{call_suffix}\n"


@dataclass(frozen=True, slots=True)
class _AssignSwitchMode(_SwitchMode):
    """Switch whose arms assign a derived value to one target variable."""

    label: ClassVar[str] = "assign"

    def accepts_assign_target(self, expected_target: str, candidate_target: str) -> bool:
        return not expected_target or candidate_target == expected_target

    def raw_method_stem(self, spec: _EnumSwitchSpec) -> str:
        if spec.assign_target:
            return spec.assign_target.lstrip("_").lower()
        return spec.enclosing_fn_name.lstrip("_")


@dataclass(frozen=True, slots=True)
class _DictTableSwitchMode(_SwitchMode):
    """Module-level enum-keyed constant dict lookup table."""

    label: ClassVar[str] = "dict_table"

    def raw_method_stem(self, spec: _EnumSwitchSpec) -> str:
        if spec.dict_name:
            return spec.dict_name.lstrip("_").lower()
        return spec.enclosing_fn_name.lstrip("_")

    def estimated_net_loc(self, span: int) -> int:
        return -max(span, 2)

    def accepts_lead(
        self,
        spec: _EnumSwitchSpec,
        tree: ast.Module,
        valid_members: frozenset[str],
    ) -> bool:
        covered = frozenset(m for arm in spec.arms for m in arm.members)
        _rew_replacements, _rew_unrewritten_refs = _dict_table_usage_rewriter(tree, table_name=spec.dict_name, method_name='_', exhaustive=valid_members.issubset(covered), decl_line=spec.start_line, decl_end_line=spec.end_line)
        return bool(_rew_replacements)

    def build_consumer_edits(
        self,
        *,
        snapshot: CodemodSourceSnapshot,
        consumer_parsed: ParsedModule,
        consumer_tree: ast.Module,
        spec: _EnumSwitchSpec,
        valid_members: frozenset[str],
        method_name: str,
        captured_params: Sequence[str],
        rationale: str,
    ) -> list[NominalSourceEdit]:
        return _build_dict_table_consumer_edits(
            snapshot=snapshot,
            consumer_parsed=consumer_parsed,
            consumer_tree=consumer_tree,
            spec=spec,
            valid_members=valid_members,
            method_name=method_name,
            rationale=rationale,
        )


_UNRESOLVED_SWITCH_MODE = _UnresolvedSwitchMode()
_RETURN_SWITCH_MODE = _ReturnSwitchMode()
_ASSIGN_SWITCH_MODE = _AssignSwitchMode()
_DICT_TABLE_SWITCH_MODE = _DictTableSwitchMode()


def _snake_case(name: str) -> str:
    return _CAMEL_TO_SNAKE_RE.sub("_", name).lower()


def _unparse_trimmed(node: ast.AST) -> str:
    return ast.unparse(node).strip()


def _classify_compare_op(node: ast.AST) -> _CompareOpKind:
    match node:
        case ast.Is() | ast.Eq():
            return _CompareOpKind.EQ
        case ast.IsNot() | ast.NotEq():
            return _CompareOpKind.NEQ
        case ast.In():
            return _CompareOpKind.IN
        case ast.NotIn():
            return _CompareOpKind.NOT_IN
        case ast.Or():
            return _CompareOpKind.OR
        case ast.And():
            return _CompareOpKind.AND
        case _:
            return _CompareOpKind.UNKNOWN


def _extract_literal_container_items(node: ast.AST) -> tuple[ast.expr, ...] | None:
    match node:
        case ast.Set(elts=elts) | ast.Tuple(elts=elts) | ast.List(elts=elts):
            return tuple(elts)
        case ast.Call(func=ast.Name(id=callee), args=[only_arg], keywords=[]) if callee in _CONTAINER_CALL_NAMES:
            return _extract_literal_container_items(only_arg)
        case _:
            return None


def _extract_enum_member_attr(node: ast.AST) -> tuple[str, str] | None:
    match node:
        case ast.Attribute(value=ast.Name(id=owner), attr=attr):
            return (owner, attr)
        case _:
            return None


def _parse_enum_test_clause(
    node: ast.expr, enum_local_name: str, valid_members: frozenset[str]
) -> tuple[str, tuple[str, ...], bool] | None:
    def _member_of(expr: ast.AST) -> str | None:
        pair = _extract_enum_member_attr(expr)
        if pair is None:
            return None
        owner, member = pair
        return member if owner == enum_local_name and member in valid_members else None

    match node:
        case ast.Compare(left=left, ops=[op], comparators=[right]):
            op_kind = _classify_compare_op(op)
            if op_kind.is_equality:
                if (right_m := _member_of(right)) is not None:
                    return (_unparse_trimmed(left), (right_m,), op_kind.is_negated)
                if (left_m := _member_of(left)) is not None:
                    return (_unparse_trimmed(right), (left_m,), op_kind.is_negated)
            elif op_kind.is_membership:
                items = _extract_literal_container_items(right)
                if not items:
                    return None
                members: list[str] = []
                for item in items:
                    m = _member_of(item)
                    if m is None:
                        return None
                    if m not in members:
                        members.append(m)
                return (_unparse_trimmed(left), tuple(members), op_kind.is_negated)
        case ast.BoolOp(op=ast.Or(), values=values):
            subject: str | None = None
            members = []
            for value in values:
                sub = _parse_enum_test_clause(value, enum_local_name, valid_members)
                if sub is None:
                    return None
                sub_expr, sub_members, sub_neg = sub
                if sub_neg:
                    return None
                if subject is None:
                    subject = sub_expr
                elif subject != sub_expr:
                    return None
                for m in sub_members:
                    if m not in members:
                        members.append(m)
            if subject is not None and members:
                return (subject, tuple(members), False)
    return None


def _extract_match_pattern(
    pattern: ast.pattern, enum_local_name: str, valid_members: frozenset[str]
) -> tuple[tuple[str, ...], bool] | None:
    members: list[str] = []
    is_wildcard = False
    supported = True

    def _visit(pat: ast.pattern) -> None:
        nonlocal is_wildcard, supported
        match pat:
            case ast.MatchValue(value=val):
                pair = _extract_enum_member_attr(val)
                if pair is None or pair[0] != enum_local_name or pair[1] not in valid_members:
                    supported = False
                elif pair[1] not in members:
                    members.append(pair[1])
            case ast.MatchOr(patterns=subs):
                for sub in subs:
                    _visit(sub)
                    if not supported or is_wildcard:
                        supported = False
                        return
            case ast.MatchAs(pattern=None, name=None):
                is_wildcard = True
            case _:
                supported = False

    _visit(pattern)
    if not supported:
        return None
    if is_wildcard:
        return ((), True)
    return (tuple(members), False) if members else None


def _extract_dict_literal(node: ast.AST) -> ast.Dict | None:
    match node:
        case ast.Dict():
            return node
        case ast.Call(func=ast.Name(id=callee), args=[only_arg], keywords=[]) if callee in _DICT_WRAPPER_CALL_NAMES:
            return _extract_dict_literal(only_arg)
        case _:
            return None


def _extract_mapping_value_annotation(annotation: ast.AST) -> str:
    match annotation:
        case ast.Subscript(value=ast.Name(id=base), slice=slc) if base in _MAPPING_WRAPPER_NAMES:
            return _extract_mapping_value_annotation(slc)
        case ast.Subscript(value=ast.Name(id=base), slice=slc) if base in _MAPPING_TYPE_NAMES:
            pair_items = _extract_literal_container_items(slc)
            if pair_items is not None and len(pair_items) == 2:
                return _unparse_trimmed(pair_items[1])
    return ""


def _extract_bool_constant(expr: ast.AST) -> bool | None:
    match expr:
        case ast.Constant(value=True):
            return True
        case ast.Constant(value=False):
            return False
        case _:
            return None


def _is_load_ctx(ctx: ast.expr_context) -> bool:
    match ctx:
        case ast.Load():
            return True
        case _:
            return False


@dataclass(frozen=True)
class _StmtInfo:
    return_value: ast.expr | None = None
    assign_target: str = ""
    assign_value: ast.expr | None = None
    if_node: ast.If | None = None
    match_node: ast.Match | None = None
    raise_node: ast.Raise | None = None
    dict_node: ast.Dict | None = None
    dict_assign_name: str = ""
    dict_value_ann: str = ""

    def inline_value_mode(self) -> tuple[_SwitchMode, ast.expr] | None:
        if self.return_value is not None:
            return (_RETURN_SWITCH_MODE, self.return_value)
        if self.assign_value is not None:
            return (_ASSIGN_SWITCH_MODE, self.assign_value)
        return None

    def extract_return_value(self) -> ast.expr | None:
        return self.return_value

    def extract_raise(self) -> ast.Raise | None:
        return self.raise_node

    def extract_if(self) -> ast.If | None:
        return self.if_node

    def extract_match(self) -> ast.Match | None:
        return self.match_node

    def dict_table_node(self) -> ast.Dict | None:
        return self.dict_node if self.dict_assign_name else None


def _inspect_stmt(stmt: ast.stmt) -> _StmtInfo:
    match stmt:
        case ast.Return(value=val):
            return _StmtInfo(return_value=val)
        case ast.Assign(targets=[ast.Name(id=tname)], value=val):
            extracted = _extract_dict_literal(val)
            return _StmtInfo(
                assign_target=tname, assign_value=val,
                dict_node=extracted, dict_assign_name=tname if extracted is not None else "",
            )
        case ast.AnnAssign(target=ast.Name(id=tname), annotation=ann, value=val) if val is not None:
            extracted = _extract_dict_literal(val)
            return _StmtInfo(
                assign_target=tname, assign_value=val,
                dict_node=extracted, dict_assign_name=tname if extracted is not None else "",
                dict_value_ann=_extract_mapping_value_annotation(ann) if extracted is not None else "",
            )
        case ast.If():
            return _StmtInfo(if_node=stmt)
        case ast.Match():
            return _StmtInfo(match_node=stmt)
        case ast.Raise():
            return _StmtInfo(raise_node=stmt)
        case _:
            return _StmtInfo()


@dataclass(frozen=True)
class _ExprShapeInfo:
    enum_local_name: str
    valid_members: frozenset[str]
    if_exp: ast.IfExp | None = None
    inline_dict: ast.Dict | None = None
    inline_dict_subj: ast.expr | None = None
    inline_dict_default: ast.expr | None = None
    bool_clause: tuple[str, tuple[str, ...], bool] | None = None

    def inline_dict_lookup(self) -> tuple[ast.Dict, ast.expr, ast.expr | None] | None:
        if self.inline_dict is not None and self.inline_dict_subj is not None:
            return (self.inline_dict, self.inline_dict_subj, self.inline_dict_default)
        return None

    def matches_inline_switch_expr(self) -> bool:
        if self.if_exp is not None:
            return _parse_enum_test_clause(self.if_exp.test, self.enum_local_name, self.valid_members) is not None
        return self.inline_dict_lookup() is not None or self.bool_clause is not None


def _inspect_expr_shape(
    expr: ast.expr, enum_local_name: str, valid_members: frozenset[str]
) -> _ExprShapeInfo:
    match expr:
        case ast.IfExp():
            return _ExprShapeInfo(enum_local_name, valid_members, if_exp=expr)
        case ast.Subscript(value=val, slice=slc) if (extracted := _extract_dict_literal(val)) is not None:
            return _ExprShapeInfo(enum_local_name, valid_members, inline_dict=extracted, inline_dict_subj=slc)
        case ast.Call(func=ast.Attribute(value=val, attr="get"), args=args, keywords=[]) if len(args) in {1, 2} and (extracted := _extract_dict_literal(val)) is not None:
            return _ExprShapeInfo(
                enum_local_name, valid_members, inline_dict=extracted,
                inline_dict_subj=args[0], inline_dict_default=args[1] if len(args) == 2 else None,
            )
        case ast.Compare() | ast.BoolOp():
            return _ExprShapeInfo(
                enum_local_name, valid_members,
                bool_clause=_parse_enum_test_clause(expr, enum_local_name, valid_members),
            )
        case _:
            return _ExprShapeInfo(enum_local_name, valid_members)


def _scan_arm_safety_and_deps(nodes: Iterable[ast.AST]) -> tuple[list[str], set[str], str]:
    """Collect `(loaded_names, stored_names, forbidden_reason)` across AST arm expressions."""
    loaded_names: list[str] = []
    loaded_seen: set[str] = set()
    stored_names: set[str] = set()
    forbidden_reason = ""

    def _flag(reason: str) -> None:
        nonlocal forbidden_reason
        if not forbidden_reason:
            forbidden_reason = reason

    def _merge_sub(sub_node: ast.AST, bound: set[str]) -> None:
        sub_loaded, _sub_stored, sub_forb = _scan_arm_safety_and_deps((sub_node,))
        if sub_forb:
            _flag(sub_forb)
        for name in sub_loaded:
            if name not in bound and name not in loaded_seen:
                loaded_seen.add(name)
                loaded_names.append(name)

    def _scan_comp(generators: Sequence[ast.comprehension], elts: Sequence[ast.AST]) -> None:
        bound: set[str] = set()
        for gen in generators:
            _merge_sub(gen.iter, bound)
            _l, sub_stored, _f = _scan_arm_safety_and_deps((gen.target,))
            bound.update(sub_stored)
            for cond in gen.ifs:
                _merge_sub(cond, bound)
        for elt in elts:
            _merge_sub(elt, bound)

    def _visit(node: ast.AST) -> None:
        match node:
            case ast.Name(id=name, ctx=ctx):
                if _is_load_ctx(ctx):
                    if name not in loaded_seen:
                        loaded_seen.add(name)
                        loaded_names.append(name)
                else:
                    stored_names.add(name)
            case ast.Yield():
                _flag("arm contains `yield`")
            case ast.YieldFrom():
                _flag("arm contains `yield from`")
            case ast.Await():
                _flag("arm contains `await`")
            case ast.Break():
                _flag("arm contains `break`")
            case ast.Continue():
                _flag("arm contains `continue`")
            case ast.Nonlocal():
                _flag("arm contains `nonlocal`")
            case ast.Global():
                _flag("arm contains `global`")
            case ast.Call(func=ast.Name(id="super")):
                _flag("arm calls `super()`")
                for child in ast.iter_child_nodes(node):
                    _visit(child)
            case ast.ListComp(generators=gens, elt=elt) | ast.SetComp(generators=gens, elt=elt) | ast.GeneratorExp(generators=gens, elt=elt):
                _scan_comp(gens, (elt,))
            case ast.DictComp(generators=gens, key=key, value=val):
                _scan_comp(gens, (key, val))
            case ast.Lambda(args=args, body=body):
                _merge_sub(body, _arg_names(args))
            case _:
                for child in ast.iter_child_nodes(node):
                    _visit(child)

    for root in nodes:
        _visit(root)
    return loaded_names, stored_names, forbidden_reason


def _arg_names(args: ast.arguments) -> set[str]:
    names = {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _arg_annotations(args: ast.arguments) -> dict[str, str]:
    return {
        arg.arg: _unparse_trimmed(arg.annotation)
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)
        if arg.annotation is not None
    }


class _EnclosingScopeFinder:
    """Locate the statement (and enclosing function/body list) at `target_line`."""

    def __init__(self, target_line: int) -> None:
        self._target_line = target_line
        self.enclosing_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
        self.enclosing_class: ast.ClassDef | None = None
        self.body_list: list[ast.stmt] | None = None
        self.stmt_index: int = -1
        self.is_async_fn: bool = False
        self.fn_local_names: set[str] = set()
        self.fn_param_anns: dict[str, str] = {}
        self.fn_return_ann: str = ""
        self._fn_stack: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, bool]] = []
        self._class_stack: list[ast.ClassDef] = []

    def locate_body(self, tree: ast.Module) -> tuple[list[ast.stmt], int] | None:
        self._scan_body(tree.body)
        return (self.body_list, self.stmt_index) if self.body_list is not None and self.stmt_index >= 0 else None

    def is_in_function(self) -> bool:
        return self.enclosing_fn is not None

    def enclosing_fn_name(self) -> str:
        return self.enclosing_fn.name if self.enclosing_fn is not None else ""

    def spans_whole_enclosing_fn(self, body: list[ast.stmt], start_idx: int, end_idx: int) -> bool:
        return self.enclosing_fn is not None and body is self.enclosing_fn.body and start_idx == 0 and end_idx == len(body) - 1

    def _scan_body(self, body: list[ast.stmt]) -> bool:
        for idx, stmt in enumerate(body):
            s_start = statement_start_line(stmt)
            s_end = stmt.end_lineno or stmt.lineno
            if stmt.lineno == self._target_line or s_start == self._target_line:
                self.body_list = body
                self.stmt_index = idx
                if self._fn_stack:
                    fn, is_async = self._fn_stack[-1]
                    self.enclosing_fn = fn
                    self.is_async_fn = is_async
                    self.fn_param_anns = _arg_annotations(fn.args)
                    self.fn_local_names = _collect_function_local_names(fn)
                    if fn.returns is not None:
                        self.fn_return_ann = _unparse_trimmed(fn.returns)
                if self._class_stack:
                    self.enclosing_class = self._class_stack[-1]
                return True
            if s_start <= self._target_line <= s_end and self._descend(stmt):
                return True
        return False

    def _descend(self, stmt: ast.stmt) -> bool:
        match stmt:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                self._fn_stack.append((stmt, isinstance(stmt, ast.AsyncFunctionDef)))
                found = self._scan_body(stmt.body)
                self._fn_stack.pop()
                return found
            case ast.ClassDef():
                self._class_stack.append(stmt)
                found = self._scan_body(stmt.body)
                self._class_stack.pop()
                return found
            case ast.If(body=body, orelse=orelse) | ast.For(body=body, orelse=orelse) | ast.AsyncFor(body=body, orelse=orelse) | ast.While(body=body, orelse=orelse):
                return self._scan_body(body) or self._scan_body(orelse)
            case ast.With(body=body) | ast.AsyncWith(body=body):
                return self._scan_body(body)
            case ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody) | ast.TryStar(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody):
                return (
                    self._scan_body(body)
                    or any(self._scan_body(h.body) for h in handlers)
                    or self._scan_body(orelse)
                    or self._scan_body(finalbody)
                )
            case ast.Match(cases=cases):
                return any(self._scan_body(c.body) for c in cases)
            case _:
                return False


def _collect_bound_names_in_stmts(stmts: Iterable[ast.stmt]) -> set[str]:
    names: set[str] = set()

    def _visit(node: ast.AST) -> None:
        match node:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
                names.add(name)
            case ast.Name(id=name, ctx=ctx) if not _is_load_ctx(ctx):
                names.add(name)
            case ast.ExceptHandler(name=name):
                if name:
                    names.add(name)
                for child in ast.iter_child_nodes(node):
                    _visit(child)
            case _:
                for child in ast.iter_child_nodes(node):
                    _visit(child)

    for stmt in stmts:
        _visit(stmt)
    return names


def _collect_function_local_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    return _arg_names(fn.args) | _collect_bound_names_in_stmts(fn.body)


def _collect_enum_members(class_node: ast.ClassDef) -> tuple[str, ...]:
    members: list[str] = []
    for stmt in class_node.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name)]) if not name.startswith("_"):
                members.append(name)
            case ast.AnnAssign(target=ast.Name(id=name), value=val) if val is not None and not name.startswith("_"):
                members.append(name)
    return tuple(members)


@dataclass(frozen=True)
class _EnumSwitchArm:
    """One normalized dispatch arm on a set of Enum members."""

    members: tuple[str, ...]
    negated: bool
    value_expr: ast.expr | None
    raise_node: ast.Raise | None = None

    def expr_nodes(self) -> tuple[ast.AST, ...]:
        out: list[ast.AST] = []
        if self.value_expr is not None:
            out.append(self.value_expr)
        if self.raise_node is not None:
            out.append(self.raise_node)
        return tuple(out)


@dataclass(frozen=True)
class _EnumSwitchSpec:
    """Normalized IR for an `if`/`elif`, `match`/`case`, ternary, or inline dict switch."""

    mode: _SwitchMode
    subject_expr: str
    arms: tuple[_EnumSwitchArm, ...]
    default_expr: ast.expr | None
    default_raise: ast.Raise | None
    start_line: int
    end_line: int
    indent: str
    assign_target: str = ""
    dict_name: str = ""
    dict_value_ann: str = ""
    return_ann: str = ""
    is_whole_fn_body: bool = False
    enclosing_fn_name: str = ""
    fn_local_names: frozenset[str] = frozenset()
    fn_param_anns: Mapping[str, str] = None  # type: ignore[assignment]

    def all_body_nodes(self) -> tuple[ast.AST, ...]:
        nodes: list[ast.AST] = []
        for arm in self.arms:
            nodes.extend(arm.expr_nodes())
        if self.default_expr is not None:
            nodes.append(self.default_expr)
        if self.default_raise is not None:
            nodes.append(self.default_raise)
        return tuple(nodes)

    def single_bool_predicate_condition(self, enum_name: str) -> str | None:
        if len(self.arms) != 1:
            return None
        arm_val = self.arms[0].value_expr
        def_val = self.default_expr
        if arm_val is None or def_val is None:
            return None
        arm_bool = _extract_bool_constant(arm_val)
        def_bool = _extract_bool_constant(def_val)
        if arm_bool is True and def_bool is False:
            return _render_enum_condition(enum_name, self.arms[0].members, self.arms[0].negated)
        if arm_bool is False and def_bool is True:
            return _render_enum_condition(enum_name, self.arms[0].members, not self.arms[0].negated)
        return None


def _build_switch_spec(
    *,
    mode: _SwitchMode,
    subject_expr: str,
    arms: tuple[_EnumSwitchArm, ...],
    default_expr: ast.expr | None,
    default_raise: ast.Raise | None,
    start_line: int,
    end_line: int,
    indent: str,
    finder: _EnclosingScopeFinder,
    is_whole_fn_body: bool,
    assign_target: str = "",
    dict_name: str = "",
    dict_value_ann: str = "",
    return_ann_override: str = "",
) -> _EnumSwitchSpec:
    ret_ann = return_ann_override
    if not ret_ann and is_whole_fn_body:
        ret_ann = mode.default_return_annotation(finder.fn_return_ann)
    return _EnumSwitchSpec(
        mode=mode,
        subject_expr=subject_expr,
        arms=arms,
        default_expr=default_expr,
        default_raise=default_raise,
        start_line=start_line,
        end_line=end_line,
        indent=indent,
        assign_target=assign_target,
        dict_name=dict_name,
        dict_value_ann=dict_value_ann,
        return_ann=ret_ann,
        is_whole_fn_body=is_whole_fn_body,
        enclosing_fn_name=finder.enclosing_fn_name(),
        fn_local_names=frozenset(finder.fn_local_names),
        fn_param_anns=dict(finder.fn_param_anns),
    )


def _dict_table_usage_rewriter(_root: ast.AST, table_name: str, method_name: str, exhaustive: bool, decl_line: int, decl_end_line: int):
    _table_name = table_name
    _method_name = method_name
    _exhaustive = exhaustive
    _decl_line = decl_line
    _decl_end_line = decl_end_line
    replacements: list[_TextSpanEdit] = []
    unrewritten_refs: list[int] = []
    _handled_name_ids: set[int] = set()

    def _record_lookup(node: ast.expr, subject_expr: str) -> None:
        end_col = node.end_col_offset
        if node.end_lineno == node.lineno and end_col is not None:
            replacements.append(_TextSpanEdit(lineno=node.lineno, col_offset=node.col_offset, end_col_offset=end_col, replacement=f'{subject_expr}.{_method_name}'))

    def _visit_children(_cur: ast.AST) -> None:
        for _ch in ast.iter_child_nodes(_cur):
            _visit(_ch)

    def _visit(_node: ast.AST) -> None:
        match _node:
            case ast.Subscript():
                owner = _CollapseAstProbe().name_id(_node.value)
                if owner == _table_name and _is_load_ctx(_node.ctx):
                    _handled_name_ids.add(id(_node.value))
                    subj = _unparse_trimmed(_node.slice)
                    _visit(_node.slice)
                    _record_lookup(_node, subj)
                    return
                _visit_children(_node)
            case ast.Call():
                if not _exhaustive:
                    _visit_children(_node)
                    return
                if len(_node.args) != 1 or _node.keywords:
                    _visit_children(_node)
                    return
                attr_node = _node.func if isinstance(_node.func, ast.Attribute) else None
                if attr_node is None or attr_node.attr != 'get':
                    _visit_children(_node)
                    return
                if _CollapseAstProbe().name_id(attr_node.value) != _table_name:
                    _visit_children(_node)
                    return
                _handled_name_ids.add(id(attr_node.value))
                subj = _unparse_trimmed(_node.args[0])
                _visit(_node.args[0])
                _record_lookup(_node, subj)
            case ast.Name():
                if _node.id != _table_name:
                    return
                if id(_node) in _handled_name_ids:
                    return
                if _decl_line <= _node.lineno <= _decl_end_line:
                    return
                unrewritten_refs.append(_node.lineno)
            case _:
                _visit_children(_node)
    _visit(_root)
    return (replacements, unrewritten_refs)


def _is_enum_class(snapshot: CodemodSourceSnapshot, cls_obj: OverlapClass) -> bool:
    """Return True iff `cls_obj` inherits from a standard `enum.Enum` base."""
    verdicts = snapshot.class_overlap_verdicts
    lineage: list[str] = [cls_obj.symbol]
    try:
        lineage.extend(sym for sym in verdicts.linearized(cls_obj.symbol) if sym != cls_obj.symbol)
    except (ValueError, NeedsInput):
        lineage.extend(cls_obj.facts.resolved_base_symbols)
    for sym in lineage:
        if sym.rsplit(".", 1)[-1] in _ENUM_BASE_NAMES:
            return True
    for raw in cls_obj.facts.declared_base_names:
        if raw.rsplit(".", 1)[-1] in _ENUM_BASE_NAMES:
            return True
    return False


def _enum_local_name_in_module(
    enum_cls: OverlapClass,
    consumer_parsed: ParsedModule,
    consumer_bindings: _TopLevelBindingsCollector,
) -> str | None:
    """Find the local name bound to `enum_cls` in `consumer_parsed`."""
    if consumer_parsed.file_path == enum_cls.file_path:
        return enum_cls.facts.simple_name
    active = _active_targets_in_module(
        parsed=consumer_parsed,
        bindings=consumer_bindings,
        specs_by_name={enum_cls.facts.simple_name: enum_cls.facts.simple_name},
        dropped_by_module={
            enum_cls.facts.module_name: frozenset({enum_cls.facts.simple_name})
        },
    )
    if active:
        return next(iter(active))
    return None


def _line_indent(source_lines: Sequence[str], lineno: int) -> str:
    line = source_lines[lineno - 1]
    return line[: len(line) - len(line.lstrip(" "))]


def _extract_dict_arms(
    dict_node: ast.Dict,
    enum_local_name: str,
    valid_members: frozenset[str],
) -> tuple[_EnumSwitchArm, ...] | None:
    """Validate and extract arms from an enum-keyed dict literal `{E.A: v1, E.B: v2}`."""
    if len(dict_node.keys) < 2:
        return None
    arms: list[_EnumSwitchArm] = []
    seen_members: set[str] = set()
    for key, val in zip(dict_node.keys, dict_node.values, strict=True):
        if key is None:
            return None
        pair = _extract_enum_member_attr(key)
        if pair is None:
            return None
        owner, member = pair
        if owner != enum_local_name or member not in valid_members:
            return None
        if member in seen_members:
            return None
        seen_members.add(member)
        arms.append(_EnumSwitchArm(members=(member,), negated=False, value_expr=val))
    return tuple(arms)


def _extract_single_arm_outcome(
    body: Sequence[ast.stmt],
    expected_mode: _SwitchMode,
    expected_assign_target: str,
) -> tuple[_SwitchMode, str, ast.expr | None, ast.Raise | None] | None:
    """Check that a branch body is a single `return <expr>`, `target = <expr>`, or `raise ...`."""
    if len(body) != 1:
        return None
    cls = _inspect_stmt(body[0])
    val_pair = cls.inline_value_mode()
    if val_pair is not None:
        mode, val_expr = val_pair
        if not expected_mode.matches(mode):
            return None
        if not mode.accepts_assign_target(expected_assign_target, cls.assign_target):
            return None
        return (mode, cls.assign_target, val_expr, None)
    raise_node = cls.extract_raise()
    if raise_node is not None:
        return (expected_mode, expected_assign_target, None, raise_node)
    return None


def _extract_inline_expr_switch(
    *,
    stmt: ast.stmt,
    mode: _SwitchMode,
    expr: ast.expr,
    assign_target: str,
    enum_local_name: str,
    valid_members: frozenset[str],
    indent: str,
    finder: _EnclosingScopeFinder,
    is_whole: bool,
) -> _EnumSwitchSpec | None:
    shape = _inspect_expr_shape(expr, enum_local_name, valid_members)
    start_ln = statement_start_line(stmt)
    end_ln = stmt.end_lineno or stmt.lineno
    if_exp = shape.if_exp
    if if_exp is not None:
        parsed = _parse_enum_test_clause(if_exp.test, enum_local_name, valid_members)
        if parsed is not None:
            subj, members, negated = parsed
            return _build_switch_spec(
                mode=mode,
                subject_expr=subj,
                arms=(
                    _EnumSwitchArm(members=members, negated=negated, value_expr=if_exp.body),
                ),
                default_expr=if_exp.orelse,
                default_raise=None,
                start_line=start_ln,
                end_line=end_ln,
                indent=indent,
                finder=finder,
                is_whole_fn_body=is_whole,
                assign_target=assign_target,
            )
    dict_lookup = shape.inline_dict_lookup()
    if dict_lookup is not None:
        d_node, d_subj, d_default = dict_lookup
        arms = _extract_dict_arms(d_node, enum_local_name, valid_members)
        if arms is not None:
            return _build_switch_spec(
                mode=mode,
                subject_expr=_unparse_trimmed(d_subj),
                arms=arms,
                default_expr=d_default,
                default_raise=None,
                start_line=start_ln,
                end_line=end_ln,
                indent=indent,
                finder=finder,
                is_whole_fn_body=is_whole,
                assign_target=assign_target,
            )
    bool_clause = shape.bool_clause
    if bool_clause is not None:
        subj, members, negated = bool_clause
        return _build_switch_spec(
            mode=mode,
            subject_expr=subj,
            arms=(
                _EnumSwitchArm(
                    members=members,
                    negated=negated,
                    value_expr=ast.Constant(value=True),
                ),
            ),
            default_expr=ast.Constant(value=False),
            default_raise=None,
            start_line=start_ln,
            end_line=end_ln,
            indent=indent,
            finder=finder,
            is_whole_fn_body=is_whole,
            assign_target=assign_target,
            return_ann_override="bool",
        )
    return None


def _extract_switch_spec(
    consumer_parsed: ParsedModule,
    tree: ast.Module,
    switch_line: int,
    enum_local_name: str,
    valid_members: frozenset[str],
) -> _EnumSwitchSpec:
    """Locate and normalize the switch statement / dict facade at `switch_line`."""
    finder = _EnclosingScopeFinder(switch_line)
    located = finder.locate_body(tree)
    if located is None:
        raise NeedsInput(
            f"No statement found at {consumer_parsed.file_path}:{switch_line}.",
            NeededInput.OWNER_PICK,
        )
    body, idx = located
    stmt = body[idx]
    src_lines = consumer_parsed.source.splitlines()
    indent = _line_indent(src_lines, statement_start_line(stmt))

    cls = _inspect_stmt(stmt)

    # Case 1: Module-level enum-keyed constant dict declaration.
    dict_node = cls.dict_table_node()
    if dict_node is not None and not finder.is_in_function():
        arms = _extract_dict_arms(dict_node, enum_local_name, valid_members)
        if arms is None:
            raise NeedsInput(
                f"Dict `{cls.dict_assign_name}` at line {switch_line} is not a pure `{enum_local_name}`-keyed literal map.",
                NeededInput.SOURCE_CHANGE,
            )
        return _build_switch_spec(
            mode=_DICT_TABLE_SWITCH_MODE,
            subject_expr="",
            arms=arms,
            default_expr=None,
            default_raise=None,
            start_line=statement_start_line(stmt),
            end_line=stmt.end_lineno or stmt.lineno,
            indent=indent,
            finder=finder,
            is_whole_fn_body=False,
            dict_name=cls.dict_assign_name,
            dict_value_ann=cls.dict_value_ann,
            return_ann_override=cls.dict_value_ann,
        )

    # Case 2: Inline `return` or `assign` expression (`IfExp`, inline dict lookup, or bool test).
    val_pair = cls.inline_value_mode()
    if val_pair is not None:
        mode, expr = val_pair
        is_whole = finder.spans_whole_enclosing_fn(body, idx, idx)
        spec = _extract_inline_expr_switch(
            stmt=stmt,
            mode=mode,
            expr=expr,
            assign_target=cls.assign_target,
            enum_local_name=enum_local_name,
            valid_members=valid_members,
            indent=indent,
            finder=finder,
            is_whole=is_whole,
        )
        if spec is not None:
            return spec

    # Case 3: `match <subj>: case E.M: ...`
    match_node = cls.extract_match()
    if match_node is not None:
        return _extract_match_switch(
            match_node=match_node,
            enum_local_name=enum_local_name,
            valid_members=valid_members,
            indent=indent,
            finder=finder,
            body=body,
            idx=idx,
        )

    # Case 4: `if`/`elif`/`else` chain OR consecutive early-return `if` chain.
    if_node = cls.extract_if()
    if if_node is not None:
        return _extract_if_switch(
            first_if=if_node,
            body=body,
            start_idx=idx,
            enum_local_name=enum_local_name,
            valid_members=valid_members,
            indent=indent,
            finder=finder,
        )

    raise NeedsInput(
        f"Statement at {consumer_parsed.file_path}:{switch_line} is not a supported `{enum_local_name}` switch or dict facade.",
        NeededInput.SOURCE_CHANGE,
    )


def _extract_match_switch(
    *,
    match_node: ast.Match,
    enum_local_name: str,
    valid_members: frozenset[str],
    indent: str,
    finder: _EnclosingScopeFinder,
    body: list[ast.stmt],
    idx: int,
) -> _EnumSwitchSpec:
    subj = _unparse_trimmed(match_node.subject)
    mode: _SwitchMode = _UNRESOLVED_SWITCH_MODE
    assign_target = ""
    arms: list[_EnumSwitchArm] = []
    default_expr: ast.expr | None = None
    default_raise: ast.Raise | None = None

    for case in match_node.cases:
        guard = case.guard
        if guard is not None:
            raise NeedsInput(
                f"`match` case at line {match_node.lineno} has a guard; cannot push mechanically.",
                NeededInput.PROOF,
            )
        parsed = _extract_match_pattern(case.pattern, enum_local_name, valid_members)
        if parsed is None:
            raise NeedsInput(
                f"`match` case at line {match_node.lineno} does not match pure `{enum_local_name}` members.",
                NeededInput.SOURCE_CHANGE,
            )
        members, is_wildcard = parsed
        outcome = _extract_single_arm_outcome(case.body, mode, assign_target)
        if outcome is None:
            raise NeedsInput(
                f"`match` case body at line {match_node.lineno} is not a single return/assignment/raise.",
                NeededInput.SOURCE_CHANGE,
            )
        mode, assign_target, val_expr, raise_node = outcome
        if is_wildcard:
            default_expr = val_expr
            default_raise = raise_node
        else:
            arms.append(
                _EnumSwitchArm(
                    members=members,
                    negated=False,
                    value_expr=val_expr,
                    raise_node=raise_node,
                )
            )

    if not arms:
        raise NeedsInput(
            f"`match` at line {match_node.lineno} has no pushable value arms.",
            NeededInput.SOURCE_CHANGE,
        )
    mode.require_resolved(kind_label="match", line=match_node.lineno)
    return _build_switch_spec(
        mode=mode,
        subject_expr=subj,
        arms=tuple(arms),
        default_expr=default_expr,
        default_raise=default_raise,
        start_line=statement_start_line(match_node),
        end_line=match_node.end_lineno or match_node.lineno,
        indent=indent,
        finder=finder,
        is_whole_fn_body=finder.spans_whole_enclosing_fn(body, idx, idx),
        assign_target=assign_target,
    )


def _fold_consecutive_early_returns(
    *,
    body: list[ast.stmt],
    start_idx: int,
    subject: str,
    enum_local_name: str,
    valid_members: frozenset[str],
    arms: list[_EnumSwitchArm],
) -> tuple[int, ast.expr | None, ast.Raise | None]:
    """Fold consecutive early-return `if` statements on `subject` plus a trailing fallback."""
    end_idx = start_idx
    default_expr: ast.expr | None = None
    default_raise: ast.Raise | None = None
    cursor = start_idx + 1
    while cursor < len(body):
        next_cls = _inspect_stmt(body[cursor])
        next_if = next_cls.extract_if()
        if next_if is not None:
            if next_if.orelse:
                break
            parsed = _parse_enum_test_clause(next_if.test, enum_local_name, valid_members)
            if parsed is None or parsed[0] != subject:
                break
            outcome = _extract_single_arm_outcome(next_if.body, _RETURN_SWITCH_MODE, "")
            if outcome is None:
                break
            arms.append(
                _EnumSwitchArm(
                    members=parsed[1],
                    negated=parsed[2],
                    value_expr=outcome[2],
                    raise_node=outcome[3],
                )
            )
            end_idx = cursor
            cursor += 1
            continue
        ret_val = next_cls.extract_return_value()
        if ret_val is not None:
            default_expr = ret_val
            end_idx = cursor
            break
        raise_val = next_cls.extract_raise()
        if raise_val is not None:
            default_raise = raise_val
            end_idx = cursor
            break
        break
    return (end_idx, default_expr, default_raise)


def _extract_if_switch(
    *,
    first_if: ast.If,
    body: list[ast.stmt],
    start_idx: int,
    enum_local_name: str,
    valid_members: frozenset[str],
    indent: str,
    finder: _EnclosingScopeFinder,
) -> _EnumSwitchSpec:
    subject: str | None = None
    mode: _SwitchMode = _UNRESOLVED_SWITCH_MODE
    assign_target = ""
    arms: list[_EnumSwitchArm] = []
    default_expr: ast.expr | None = None
    default_raise: ast.Raise | None = None
    end_idx = start_idx

    cur: ast.If | None = first_if
    has_orelse_default = False
    while cur is not None:
        parsed = _parse_enum_test_clause(cur.test, enum_local_name, valid_members)
        if parsed is None:
            raise NeedsInput(
                f"`if` condition at line {cur.lineno} is not a pure `{enum_local_name}` comparison.",
                NeededInput.SOURCE_CHANGE,
            )
        subj, members, negated = parsed
        if subject is None:
            subject = subj
        elif subject != subj:
            raise NeedsInput(
                f"`if`/`elif` chain mixes subjects `{subject}` and `{subj}`.",
                NeededInput.PROOF,
            )
        outcome = _extract_single_arm_outcome(cur.body, mode, assign_target)
        if outcome is None:
            raise NeedsInput(
                f"`if` arm at line {cur.lineno} is not a single return/assignment/raise.",
                NeededInput.SOURCE_CHANGE,
            )
        mode, assign_target, val_expr, raise_node = outcome
        arms.append(
            _EnumSwitchArm(
                members=members,
                negated=negated,
                value_expr=val_expr,
                raise_node=raise_node,
            )
        )
        if not cur.orelse:
            cur = None
        else:
            nested_if = (
                _inspect_stmt(cur.orelse[0]).extract_if()
                if len(cur.orelse) == 1
                else None
            )
            if nested_if is not None:
                cur = nested_if
            else:
                else_outcome = _extract_single_arm_outcome(cur.orelse, mode, assign_target)
                if else_outcome is None:
                    raise NeedsInput(
                        f"`else` arm at line {cur.orelse[0].lineno} is not a single return/assignment/raise.",
                        NeededInput.SOURCE_CHANGE,
                    )
                mode, assign_target, default_expr, default_raise = else_outcome
                has_orelse_default = True
                cur = None

    if subject is None or not arms:
        raise NeedsInput(
            f"`if` chain at line {first_if.lineno} has no pushable value arms.",
            NeededInput.SOURCE_CHANGE,
        )
    mode.require_resolved(kind_label="if", line=first_if.lineno)
    end_idx, default_expr, default_raise = mode.fold_consecutive_returns(
        has_orelse_default=has_orelse_default,
        body=body,
        start_idx=start_idx,
        end_idx=end_idx,
        subject=subject,
        enum_local_name=enum_local_name,
        valid_members=valid_members,
        arms=arms,
        default_expr=default_expr,
        default_raise=default_raise,
    )

    covered: set[str] = set()
    for arm in arms:
        if arm.negated:
            covered.update(valid_members - set(arm.members))
        else:
            covered.update(arm.members)
    has_default = default_expr is not None or default_raise is not None
    if not has_default and not valid_members.issubset(covered):
        raise NeedsInput(
            f"`if` switch on `{enum_local_name}` at line {first_if.lineno} neither covers all members nor has a default fallback.",
            NeededInput.PROOF,
        )

    end_stmt = body[end_idx]
    return _build_switch_spec(
        mode=mode,
        subject_expr=subject,
        arms=tuple(arms),
        default_expr=default_expr,
        default_raise=default_raise,
        start_line=statement_start_line(first_if),
        end_line=end_stmt.end_lineno or end_stmt.lineno,
        indent=indent,
        finder=finder,
        is_whole_fn_body=finder.spans_whole_enclosing_fn(body, start_idx, end_idx),
        assign_target=assign_target,
    )


def _derive_method_name(
    spec: _EnumSwitchSpec,
    enum_cls: OverlapClass,
    existing_members: frozenset[str],
    requested_name: str,
) -> str:
    """Validate or deterministically derive a collision-free method/property name on `enum_cls`."""
    if requested_name:
        if not _IDENTIFIER_RE.match(requested_name):
            raise NeedsInput(
                f"Invalid method name `{requested_name}`.", NeededInput.OWNER_PICK
            )
        if requested_name in existing_members:
            raise NeedsInput(
                f"`{enum_cls.qualname}` already declares `{requested_name}`.",
                NeededInput.OWNER_PICK,
            )
        return requested_name

    enum_snake = _snake_case(enum_cls.facts.simple_name)
    raw = spec.mode.raw_method_stem(spec)

    if raw.startswith(f"{enum_snake}_") and len(raw) > len(enum_snake) + 1:
        raw = raw[len(enum_snake) + 1 :]
    elif raw.endswith(f"_{enum_snake}") and len(raw) > len(enum_snake) + 1:
        raw = raw[: -(len(enum_snake) + 1)]

    if "_for_" in raw:
        prefix = raw.split("_for_", 1)[0]
        if prefix and _IDENTIFIER_RE.match(prefix):
            raw = prefix

    if not raw or not _IDENTIFIER_RE.match(raw):
        raw = "resolved_value"

    if raw not in existing_members:
        return raw
    for idx in range(2, 20):
        cand = f"{raw}_{idx}"
        if cand not in existing_members:
            return cand
    raise NeedsInput(
        f"Cannot derive a non-colliding method name on `{enum_cls.qualname}`.",
        NeededInput.OWNER_PICK,
    )


class _ImportOriginProbe(ast.NodeVisitor):
    """Find the imported module path for a locally bound name without `isinstance`."""

    def __init__(self, target_name: str) -> None:
        self._target_name = target_name
        self.module_name: str = ""

    def find(self, nodes: Sequence[ast.Import | ast.ImportFrom]) -> str:
        self.module_name = ""
        for node in nodes:
            self.visit(node)
            if self.module_name:
                return self.module_name
        return ""

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            bound = alias.asname or alias.name.split(".", 1)[0]
            if bound == self._target_name:
                self.module_name = alias.name
                return

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        for alias in node.names:
            bound = alias.asname or alias.name
            if bound == self._target_name:
                self.module_name = mod
                return


def _imported_module_for_binding(
    import_nodes: Sequence[ast.Import | ast.ImportFrom],
    name: str,
) -> str:
    return _ImportOriginProbe(name).find(import_nodes)


def _imported_module_depends_on(
    snapshot: CodemodSourceSnapshot,
    source_mod: str,
    target_mod: str,
) -> bool:
    """Return True if `source_mod` transitively imports `target_mod` (would form a cycle)."""
    if source_mod == target_mod:
        return True
    graph = snapshot.module_import_graph
    edges = graph.imported_modules_by_module
    if edges is None:
        return False
    visited: set[str] = set()
    stack: list[str] = [source_mod]
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        for dep in edges.get(cur, ()):
            if dep == target_mod:
                return True
            if dep not in visited:
                stack.append(dep)
    return False


def _resolve_arm_dependencies(
    *,
    snapshot: CodemodSourceSnapshot,
    spec: _EnumSwitchSpec,
    enum_cls: OverlapClass,
    enum_bindings: _TopLevelBindingsCollector,
    consumer_parsed: ParsedModule,
    consumer_bindings: _TopLevelBindingsCollector,
    enum_local_name: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Classify every free name in arm expressions into `(captured_params, needed_import_lines)`."""
    loaded_names, stored_names, forbidden_reason = _scan_arm_safety_and_deps(spec.all_body_nodes())

    if forbidden_reason:
        raise NeedsInput(
            f"Cannot push enum switch at line {spec.start_line}: {forbidden_reason}.",
            NeededInput.PROOF,
        )

    captured_params: list[str] = []
    needed_imports: list[str] = []
    needed_import_seen: set[str] = set()
    same_file = consumer_parsed.file_path == enum_cls.file_path
    ignored_names = _BUILTIN_NAMES | {enum_local_name, enum_cls.facts.simple_name}

    for name in loaded_names:
        if name in ignored_names:
            continue
        if name in spec.fn_local_names:
            if name in stored_names:
                raise NeedsInput(
                    f"Switch arm mutates enclosing local `{name}`; cannot push cleanly.",
                    NeededInput.PROOF,
                )
            if name not in captured_params:
                captured_params.append(name)
            continue
        if same_file or name in enum_bindings.all_bound:
            continue
        import_stmt = consumer_bindings.import_stmt_by_name.get(name)
        if import_stmt is not None:
            orig_mod = _imported_module_for_binding(consumer_bindings.import_nodes, name)
            if orig_mod and _imported_module_depends_on(snapshot, orig_mod, enum_cls.facts.module_name):
                raise NeedsInput(
                    f"Pushing switch onto `{enum_cls.qualname}` would introduce an import cycle via `{orig_mod}`.",
                    NeededInput.PROOF,
                )
            if import_stmt not in needed_import_seen:
                needed_import_seen.add(import_stmt)
                needed_imports.append(import_stmt)
            continue
        raise NeedsInput(
            f"Switch arm references consumer-module symbol `{name}` not available in `{enum_cls.facts.module_name}`.",
            NeededInput.PROOF,
        )

    return (tuple(captured_params), tuple(needed_imports))


def _render_enum_condition(enum_name: str, members: tuple[str, ...], negated: bool) -> str:
    if len(members) == 1:
        op = "is not" if negated else "is"
        return f"self {op} {enum_name}.{members[0]}"
    op = "not in" if negated else "in"
    joined = ", ".join(f"{enum_name}.{m}" for m in members)
    return f"self {op} {{{joined}}}"


class _IdentifierRenamer(ast.NodeTransformer):
    """Rename captured `self`/`cls` references inside copied arm expressions."""

    def __init__(self, rename_map: Mapping[str, str]) -> None:
        self._rename_map = rename_map

    def visit_Name(self, node: ast.Name) -> ast.AST:
        replacement = self._rename_map.get(node.id)
        if replacement is not None:
            return ast.copy_location(ast.Name(id=replacement, ctx=node.ctx), node)
        return node


def _rename_expr_identifiers(
    node: ast.AST,
    rename_map: Mapping[str, str],
) -> ast.AST:
    if not rename_map:
        return node
    cloned = ast.parse(ast.unparse(node), mode="eval").body
    return _IdentifierRenamer(rename_map).visit(cloned)


def _rename_stmt_identifiers(
    node: ast.stmt,
    rename_map: Mapping[str, str],
) -> str:
    if not rename_map:
        return _unparse_trimmed(node)
    cloned = ast.parse(ast.unparse(node)).body[0]
    return _unparse_trimmed(_IdentifierRenamer(rename_map).visit(cloned))


def _annotation_is_bound_in_enum_module(
    ann_text: str,
    *,
    same_file: bool,
    enum_bindings: _TopLevelBindingsCollector,
) -> bool:
    """Return True iff every identifier in `ann_text` is safely bound in the Enum's module."""
    if not ann_text:
        return False
    if same_file:
        return True
    try:
        expr = ast.parse(ann_text, mode="eval").body
    except SyntaxError:
        return False
    loaded_names, _stored_names, _forb = _scan_arm_safety_and_deps((expr,))
    for name in loaded_names:
        if name not in _BUILTIN_NAMES and name not in enum_bindings.all_bound:
            return False
    return True


def _captured_param_rename_map(captured_params: Sequence[str]) -> dict[str, str]:
    """Map captured `self`/`cls` to non-colliding parameter names on the Enum method."""
    used = set(captured_params) | {"self"}
    rename_map: dict[str, str] = {}
    for reserved, base in (("self", "owner"), ("cls", "owner_cls")):
        if reserved in captured_params:
            cand = base
            idx = 2
            while cand in used:
                cand = f"{base}_{idx}"
                idx += 1
            rename_map[reserved] = cand
            used.add(cand)
    return rename_map


def _render_enum_method_lines(
    *,
    enum_cls: OverlapClass,
    spec: _EnumSwitchSpec,
    method_name: str,
    captured_params: Sequence[str],
    class_indent: str,
    same_file: bool,
    enum_bindings: _TopLevelBindingsCollector,
) -> tuple[str, ...]:
    """Render the new `@property` or method lines to append to `class E(Enum):`."""
    enum_name = enum_cls.facts.simple_name
    m_ind = f"{class_indent}{_INDENT}"
    b_ind = f"{m_ind}{_INDENT}"
    ret_ann = (
        spec.return_ann
        if _annotation_is_bound_in_enum_module(
            spec.return_ann, same_file=same_file, enum_bindings=enum_bindings
        )
        else ""
    )
    ret_suffix = f" -> {ret_ann}" if ret_ann else ""
    rename_map = _captured_param_rename_map(captured_params)

    lines: list[str] = [""]
    if not captured_params:
        lines.append(f"{m_ind}@property")
        lines.append(f"{m_ind}def {method_name}(self){ret_suffix}:")
    else:
        param_parts = ["self"]
        for p in captured_params:
            p_name = rename_map.get(p, p)
            raw_ann = spec.fn_param_anns.get(p, "")
            ann = (
                raw_ann
                if _annotation_is_bound_in_enum_module(
                    raw_ann, same_file=same_file, enum_bindings=enum_bindings
                )
                else ""
            )
            param_parts.append(f"{p_name}: {ann}" if ann else p_name)
        lines.append(f"{m_ind}def {method_name}({', '.join(param_parts)}){ret_suffix}:")

    bool_cond = spec.single_bool_predicate_condition(enum_name)
    if bool_cond is not None:
        lines.append(f"{b_ind}return {bool_cond}")
        return tuple(f"{line}\n" for line in lines)

    for idx, arm in enumerate(spec.arms):
        kw = "if" if idx == 0 else "elif"
        cond = _render_enum_condition(enum_name, arm.members, arm.negated)
        lines.append(f"{b_ind}{kw} {cond}:")
        arm_raise = arm.raise_node
        arm_val = arm.value_expr
        if arm_raise is not None:
            lines.append(f"{b_ind}{_INDENT}{_rename_stmt_identifiers(arm_raise, rename_map)}")
        elif arm_val is not None:
            v_expr = _rename_expr_identifiers(arm_val, rename_map)
            lines.append(f"{b_ind}{_INDENT}return {_unparse_trimmed(v_expr)}")

    default_raise = spec.default_raise
    default_expr = spec.default_expr
    if default_raise is not None:
        lines.append(f"{b_ind}{_rename_stmt_identifiers(default_raise, rename_map)}")
    elif default_expr is not None:
        d_expr = _rename_expr_identifiers(default_expr, rename_map)
        lines.append(f"{b_ind}return {_unparse_trimmed(d_expr)}")
    else:
        lines.append(f"{b_ind}raise KeyError(self)")

    return tuple(f"{line}\n" for line in lines)


@dataclass(frozen=True, kw_only=True)
class PushEnumSwitchToOwnerOperation(RepositorySourceReprovedOperation):
    """Push an external enum switch (`if`/`elif`/`match`/dict facade) onto its `Enum` owner (IMPL-2)."""

    consumer_file_path: str
    switch_line: int
    method_name: str = ""

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        enum_cls = OverlapClass.require(snapshot, self.target)
        if not _is_enum_class(snapshot, enum_cls):
            raise NeedsInput(
                f"`{enum_cls.qualname}` is not an `Enum` class.",
                NeededInput.OWNER_PICK,
            )

        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        enum_parsed = parsed_by_path[enum_cls.file_path]
        consumer_parsed = parsed_by_path.get(self.consumer_file_path)
        if consumer_parsed is None:
            raise NeedsInput(
                f"Consumer file `{self.consumer_file_path}` is not in the active snapshot.",
                NeededInput.OWNER_PICK,
            )

        enum_tree = _CollapseAstProbe().as_module(enum_parsed.module)
        consumer_tree = _CollapseAstProbe().as_module(consumer_parsed.module)
        if enum_tree is None or consumer_tree is None:
            raise NeedsInput("Could not parse module AST.", NeededInput.PROOF)

        enum_bindings = _bindings_for_parsed_module(
            enum_parsed, enum_parsed.module_name, enum_cls.file_path
        )
        enum_bindings.collect_module(enum_tree)
        consumer_bindings = _bindings_for_parsed_module(
            consumer_parsed, consumer_parsed.module_name, consumer_parsed.file_path
        )
        consumer_bindings.collect_module(consumer_tree)

        enum_local_name = _enum_local_name_in_module(enum_cls, consumer_parsed, consumer_bindings)
        if enum_local_name is None:
            raise NeedsInput(
                f"`{enum_cls.qualname}` is not directly bound in `{consumer_parsed.file_path}`.",
                NeededInput.PROOF,
            )

        valid_members = frozenset(_collect_enum_members(enum_cls.node))
        if len(valid_members) < 2:
            raise NeedsInput(
                f"`{enum_cls.qualname}` declares fewer than 2 enum members.",
                NeededInput.SOURCE_CHANGE,
            )

        spec = _extract_switch_spec(
            consumer_parsed=consumer_parsed,
            tree=consumer_tree,
            switch_line=self.switch_line,
            enum_local_name=enum_local_name,
            valid_members=valid_members,
        )

        enum_end = enum_cls.node.end_lineno or enum_cls.node.lineno
        if (
            consumer_parsed.file_path == enum_cls.file_path
            and enum_cls.node.lineno <= spec.start_line <= enum_end
        ):
            raise NeedsInput(
                f"Switch at line {spec.start_line} is already inside `{enum_cls.qualname}`.",
                NeededInput.SOURCE_CHANGE,
            )

        existing_members = frozenset(_declared_member_names(enum_cls.node)) | valid_members
        method_name = _derive_method_name(spec, enum_cls, existing_members, self.method_name)

        captured_params, needed_imports = _resolve_arm_dependencies(
            snapshot=snapshot,
            spec=spec,
            enum_cls=enum_cls,
            enum_bindings=enum_bindings,
            consumer_parsed=consumer_parsed,
            consumer_bindings=consumer_bindings,
            enum_local_name=enum_local_name,
        )

        rationale = self.rationale_text(
            f"Pushes external `{enum_cls.facts.simple_name}` switch at "
            f"{consumer_parsed.file_path}:{spec.start_line} onto "
            f"`{enum_cls.qualname}.{method_name}` (IMPL-2)."
        )

        edits: list[NominalSourceEdit] = []

        # 1. Insert the new `@property` / method at the end of `class E(Enum):`.
        enum_src_lines = enum_parsed.source.splitlines()
        _e_start, e_end = _class_line_bounds(enum_cls.node)
        class_indent = _line_indent(enum_src_lines, enum_cls.node.lineno)
        method_lines = _render_enum_method_lines(
            enum_cls=enum_cls,
            spec=spec,
            method_name=method_name,
            captured_params=captured_params,
            class_indent=class_indent,
            same_file=(consumer_parsed.file_path == enum_cls.file_path),
            enum_bindings=enum_bindings,
        )
        edits.append(
            SourceInsertion(
                file_path=enum_cls.file_path,
                insertion_line=e_end + 1,
                inserted_lines=method_lines,
                layer=SourceInsertionLayer.CLASS_MEMBER,
                declared_member_names=(method_name,),
                rationale=rationale,
            )
        )

        # 2. Add any safe cross-module imports needed by the pushed method into `enum_cls.file_path`.
        if needed_imports:
            edits.append(
                _append_import_lines_edit(
                    enum_cls.file_path,
                    enum_parsed.source,
                    enum_tree,
                    enum_bindings.import_nodes,
                    needed_imports,
                    frozenset(),
                    rationale,
                )
            )

        # 3. Rewrite the consumer site (statement switch OR module-level dict lookup facade).
        edits.extend(
            spec.mode.build_consumer_edits(
                snapshot=snapshot,
                consumer_parsed=consumer_parsed,
                consumer_tree=consumer_tree,
                spec=spec,
                valid_members=valid_members,
                method_name=method_name,
                captured_params=captured_params,
                rationale=rationale,
            )
        )
        return tuple(edits)


def _build_dict_table_consumer_edits(
    *,
    snapshot: CodemodSourceSnapshot,
    consumer_parsed: ParsedModule,
    consumer_tree: ast.Module,
    spec: _EnumSwitchSpec,
    valid_members: frozenset[str],
    method_name: str,
    rationale: str,
) -> list[NominalSourceEdit]:
    edits: list[NominalSourceEdit] = []
    covered = frozenset(m for arm in spec.arms for m in arm.members)
    exhaustive = valid_members.issubset(covered)
    total_rewrites = 0
    any_unrewritten = False
    for parsed in snapshot.parsed_modules:
        if spec.dict_name not in parsed.source:
            continue
        mod_tree = _CollapseAstProbe().as_module(parsed.module)
        if mod_tree is None:
            continue
        is_owner_mod = parsed.file_path == consumer_parsed.file_path
        if not is_owner_mod:
            b = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
            b.collect_module(mod_tree)
            active_tbl = _active_targets_in_module(
                parsed=parsed,
                bindings=b,
                specs_by_name={spec.dict_name: spec.dict_name},
                dropped_by_module={
                    consumer_parsed.module_name: frozenset({spec.dict_name})
                },
            )
            if not active_tbl:
                continue
            local_table_name = next(iter(active_tbl))
        else:
            local_table_name = spec.dict_name
        _rewriter_replacements, _rewriter_unrewritten_refs = _dict_table_usage_rewriter(mod_tree, table_name=local_table_name, method_name=method_name, exhaustive=exhaustive, decl_line=spec.start_line if is_owner_mod else -1, decl_end_line=spec.end_line if is_owner_mod else -1)
        if _rewriter_unrewritten_refs:
            any_unrewritten = True
        if _rewriter_replacements:
            total_rewrites += len(_rewriter_replacements)
            edits.extend(
                _coalesce_line_span_edits(
                    parsed.file_path,
                    parsed.source,
                    _rewriter_replacements,
                    frozenset(),
                    rationale,
                )
            )
    if total_rewrites == 0:
        raise NeedsInput(
            f"No direct `{spec.dict_name}[x]` lookup callers found to rewrite.",
            NeededInput.PROOF,
        )
    exported_names = _AllExportFinder.in_module(consumer_tree).all_names
    if not any_unrewritten and spec.dict_name not in exported_names:
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=consumer_parsed.file_path,
                start_line=spec.start_line,
                end_line=spec.end_line,
                replacement_lines=(),
                rationale=rationale,
            )
        )
    return edits


def _find_enum_target_for_finding(
    snapshot: CodemodSourceSnapshot,
    finding: RefactorFinding,
) -> OverlapClass | None:
    """Resolve the `Enum` owner class referenced by `finding.evidence` / `authority_evidence`."""
    index = snapshot.overlap_class_index
    auth = finding.authority_evidence
    locs = (*((auth,) if auth is not None else ()), *finding.evidence)
    for loc in locs:
        for sym, facts in index.classes_by_symbol.items():
            if facts.file_path == loc.file_path and facts.line == loc.line:
                cls_obj = OverlapClass.for_symbol(snapshot, sym)
                if _is_enum_class(snapshot, cls_obj):
                    return cls_obj
    return None


def _candidate_switch_lines_in_function(
    fn_node: ast.AST,
    enum_local_name: str,
    valid_members: frozenset[str],
) -> tuple[int, ...]:
    """Find candidate switch statement start lines inside a function AST node."""
    collector = _FunctionSwitchLineCollector(enum_local_name, valid_members)
    collector.visit(fn_node)
    return tuple(collector.lines)


class _FunctionSwitchLineCollector(ast.NodeVisitor):
    """Collect start lines of `if`/`match`/inline-switch statements comparing `enum_local_name`."""

    def __init__(self, enum_local_name: str, valid_members: frozenset[str]) -> None:
        self._enum_name = enum_local_name
        self._valid_members = valid_members
        self.lines: list[int] = []
        self._seen: set[int] = set()

    def _add(self, line: int) -> None:
        if line not in self._seen:
            self._seen.add(line)
            self.lines.append(line)

    def visit_If(self, node: ast.If) -> None:
        if _parse_enum_test_clause(node.test, self._enum_name, self._valid_members) is not None:
            self._add(node.lineno)
            return
        self.generic_visit(node)

    def visit_Match(self, node: ast.Match) -> None:
        for case in node.cases:
            if _extract_match_pattern(case.pattern, self._enum_name, self._valid_members) is not None:
                self._add(node.lineno)
                return
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        ret_val = node.value
        if ret_val is None:
            return
        shape = _inspect_expr_shape(ret_val, self._enum_name, self._valid_members)
        if shape.matches_inline_switch_expr():
            self._add(node.lineno)


def evaluate_enum_switch_finding(
    synthesizer: FindingRecipeSynthesizer,
    finding: RefactorFinding,
    context: CodemodSelectorContext,
) -> FindingRecipeEvaluation | None:
    """Try synthesizing `PushEnumSwitchToOwnerOperation` recipe(s) for an IMPL-2 enum finding."""
    snapshot = context.execution_snapshot()
    enum_cls = _find_enum_target_for_finding(snapshot, finding)
    if enum_cls is None:
        return None
    valid_members = frozenset(_collect_enum_members(enum_cls.node))
    if len(valid_members) < 2:
        return None

    parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
    enum_target = SourceRewriteTarget.for_symbol(enum_cls.file_path, enum_cls.qualname)

    candidate_sites: list[tuple[str, int]] = []
    seen_sites: set[tuple[str, int]] = set()
    proj_ev = finding.projection_evidence
    evidence_locs = (*((proj_ev,) if proj_ev is not None else ()), *finding.evidence)
    for loc in evidence_locs:
        if loc.file_path == enum_cls.file_path and loc.line == enum_cls.node.lineno:
            continue
        parsed = parsed_by_path.get(loc.file_path)
        if parsed is None:
            continue
        mod_tree = _CollapseAstProbe().as_module(parsed.module)
        if mod_tree is None:
            continue
        bindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
        bindings.collect_module(mod_tree)
        enum_local = _enum_local_name_in_module(enum_cls, parsed, bindings)
        if enum_local is None:
            continue

        key = (loc.file_path, loc.line)
        if key not in seen_sites:
            seen_sites.add(key)
            candidate_sites.append(key)

        finder = _EnclosingScopeFinder(loc.line)
        located = finder.locate_body(mod_tree)
        if located is not None:
            body_list, stmt_idx = located
            target_node: ast.AST = body_list[stmt_idx]
            for sline in _candidate_switch_lines_in_function(target_node, enum_local, valid_members):
                skey = (loc.file_path, sline)
                if skey not in seen_sites:
                    seen_sites.add(skey)
                    candidate_sites.append(skey)

    proved_ops: list[PushEnumSwitchToOwnerOperation] = []
    used_method_names: set[str] = set()
    covered_ranges_by_file: dict[str, list[tuple[int, int]]] = {}
    for c_file, s_line in sorted(candidate_sites):
        existing_ranges = covered_ranges_by_file.get(c_file, ())
        if any(lo <= s_line <= hi for lo, hi in existing_ranges):
            continue
        op = PushEnumSwitchToOwnerOperation(
            target=enum_target,
            consumer_file_path=c_file,
            switch_line=s_line,
        )
        try:
            op.source_edits_from_snapshot(snapshot)
        except NeedsInput:
            continue
        parsed = parsed_by_path[c_file]
        mod_tree = _CollapseAstProbe().as_module(parsed.module)
        if mod_tree is None:
            continue
        bindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
        bindings.collect_module(mod_tree)
        enum_local = _enum_local_name_in_module(enum_cls, parsed, bindings)
        if enum_local is None:
            continue
        spec = _extract_switch_spec(parsed, mod_tree, s_line, enum_local, valid_members)
        if any(
            not (spec.end_line < lo or spec.start_line > hi)
            for lo, hi in covered_ranges_by_file.get(c_file, ())
        ):
            continue
        covered_ranges_by_file.setdefault(c_file, []).append((spec.start_line, spec.end_line))
        existing = frozenset(_declared_member_names(enum_cls.node)) | valid_members | used_method_names
        mname = _derive_method_name(spec, enum_cls, existing, "")
        used_method_names.add(mname)
        proved_ops.append(
            PushEnumSwitchToOwnerOperation(
                target=enum_target,
                consumer_file_path=c_file,
                switch_line=s_line,
                method_name=mname,
            )
        )

    if not proved_ops:
        return None

    recipe = RefactorRecipe(
        recipe_id=f"{finding.stable_id}-{proved_ops[0].operation_key()}",
        reason=(
            f"Pushes {len(proved_ops)} external `{enum_cls.facts.simple_name}` switch(es) directly "
            f"onto `{enum_cls.qualname}` as polymorphic property/method owner(s) (IMPL-2)."
        ),
    )
    try:
        for proved_op in proved_ops:
            recipe = recipe.with_proved_operation(proved_op, context)
    except (NeedsInput, ValueError):
        return None
    return synthesizer.executable_evaluation(recipe)


@dataclass(frozen=True)
class PushableEnumSwitchLead:
    """Fast-discovered pushable external enum switch / dict facade in one consumer module."""

    start_line: int
    end_line: int
    switch_mode: _SwitchMode

    @property
    def estimated_net_loc(self) -> int:
        return self.switch_mode.estimated_net_loc(self.end_line - self.start_line + 1)


def discover_pushable_enum_switches_in_module(
    consumer_tree: ast.Module,
    consumer_source: str,
    consumer_file_path: str,
    enum_local_name: str,
    valid_members: frozenset[str],
    *,
    skip_line_range: tuple[int, int] | None = None,
) -> tuple[PushableEnumSwitchLead, ...]:
    """Discover all pushable `if`/`elif`/`match`/dict-table switches on `enum_local_name` in one module."""
    collector = _ModuleEnumSwitchLeadCollector(
        consumer_tree=consumer_tree,
        consumer_source=consumer_source,
        consumer_file_path=consumer_file_path,
        enum_local_name=enum_local_name,
        valid_members=valid_members,
        skip_line_range=skip_line_range,
    )
    collector.scan()
    return tuple(collector.leads)


class _ModuleEnumSwitchLeadCollector(ast.NodeVisitor):
    """Collect candidate switch start lines in one module and validate them via `_extract_switch_spec`."""

    def __init__(
        self,
        *,
        consumer_tree: ast.Module,
        consumer_source: str,
        consumer_file_path: str,
        enum_local_name: str,
        valid_members: frozenset[str],
        skip_line_range: tuple[int, int] | None,
    ) -> None:
        self._tree = consumer_tree
        self._source = consumer_source
        self._file_path = consumer_file_path
        self._enum_name = enum_local_name
        self._valid_members = valid_members
        self._skip = skip_line_range
        self._candidate_lines: list[int] = []
        self._seen: set[int] = set()
        self.leads: list[PushableEnumSwitchLead] = []

    def _in_skip(self, line: int) -> bool:
        return self._skip is not None and self._skip[0] <= line <= self._skip[1]

    def _add_candidate(self, line: int) -> None:
        if not self._in_skip(line) and line not in self._seen:
            self._seen.add(line)
            self._candidate_lines.append(line)

    def scan(self) -> None:
        for stmt in self._tree.body:
            cls = _inspect_stmt(stmt)
            dict_node = cls.dict_table_node()
            if dict_node is not None:
                if _extract_dict_arms(dict_node, self._enum_name, self._valid_members) is not None:
                    self._add_candidate(statement_start_line(stmt))
        self.visit(self._tree)
        fake_parsed = ParsedModule(
            path=Path(self._file_path),
            module_name="",
            source=self._source,
            module=self._tree,
        )
        covered_ranges: list[tuple[int, int]] = []
        for line in sorted(self._candidate_lines):
            if any(lo <= line <= hi for lo, hi in covered_ranges):
                continue
            try:
                spec = _extract_switch_spec(
                    consumer_parsed=fake_parsed,
                    tree=self._tree,
                    switch_line=line,
                    enum_local_name=self._enum_name,
                    valid_members=self._valid_members,
                )
            except NeedsInput:
                continue
            if not spec.mode.accepts_lead(spec, self._tree, self._valid_members):
                continue
            covered_ranges.append((spec.start_line, spec.end_line))
            self.leads.append(
                PushableEnumSwitchLead(
                    start_line=spec.start_line,
                    end_line=spec.end_line,
                    switch_mode=spec.mode,
                )
            )

    def visit_If(self, node: ast.If) -> None:
        if _parse_enum_test_clause(node.test, self._enum_name, self._valid_members) is not None:
            self._add_candidate(node.lineno)
            return
        self.generic_visit(node)

    def visit_Match(self, node: ast.Match) -> None:
        for case in node.cases:
            if _extract_match_pattern(case.pattern, self._enum_name, self._valid_members) is not None:
                self._add_candidate(node.lineno)
                return
        self.generic_visit(node)


def push_enum_switch_to_owner_operation(
    enum_file_path: str,
    enum_qualname: str,
    consumer_file_path: str,
    switch_line: int,
    *,
    method_name: str = "",
    rationale: str = "",
) -> PushEnumSwitchToOwnerOperation:
    """Build a `PushEnumSwitchToOwnerOperation` pushing `consumer_file_path:switch_line` onto `enum_qualname`."""
    return PushEnumSwitchToOwnerOperation(
        target=SourceRewriteTarget.for_symbol(enum_file_path, enum_qualname),
        consumer_file_path=consumer_file_path,
        switch_line=switch_line,
        method_name=method_name,
        rationale=rationale,
    )


__all__ = (
    "PushEnumSwitchToOwnerOperation",
    "PushableEnumSwitchLead",
    "discover_pushable_enum_switches_in_module",
    "evaluate_enum_switch_finding",
    "push_enum_switch_to_owner_operation",
)
