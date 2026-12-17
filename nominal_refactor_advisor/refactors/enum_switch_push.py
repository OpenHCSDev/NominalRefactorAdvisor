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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import re
from typing import ClassVar

from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.ast_tools import NonNestedScopeVisitor, ParsedModule
from nominal_refactor_advisor.codemod_payload import (
    EmptyDefaultStringPayloadValueCodec,
    RequiredIntegerPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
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
        rew = _DictTableUsageRewriter(
            table_name=spec.dict_name,
            method_name="_",
            exhaustive=valid_members.issubset(covered),
            decl_line=spec.start_line,
            decl_end_line=spec.end_line,
        )
        rew.visit(tree)
        return bool(rew.replacements)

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


class _ShallowNodeProbe(ast.NodeVisitor):
    """Base for shallow AST probes that classify only the root node, never its descendants."""

    def generic_visit(self, node: ast.AST) -> None:
        return


class _CompareOpKindProbe(_ShallowNodeProbe):
    """Classify AST comparison / boolean operators without `isinstance`."""

    def __init__(self) -> None:
        self.kind: _CompareOpKind = _CompareOpKind.UNKNOWN

    def classify(self, node: ast.AST) -> _CompareOpKind:
        self.kind = _CompareOpKind.UNKNOWN
        self.visit(node)
        return self.kind

    def visit_Is(self, node: ast.Is) -> None:
        self.kind = _CompareOpKind.EQ

    def visit_Eq(self, node: ast.Eq) -> None:
        self.kind = _CompareOpKind.EQ

    def visit_IsNot(self, node: ast.IsNot) -> None:
        self.kind = _CompareOpKind.NEQ

    def visit_NotEq(self, node: ast.NotEq) -> None:
        self.kind = _CompareOpKind.NEQ

    def visit_In(self, node: ast.In) -> None:
        self.kind = _CompareOpKind.IN

    def visit_NotIn(self, node: ast.NotIn) -> None:
        self.kind = _CompareOpKind.NOT_IN

    def visit_Or(self, node: ast.Or) -> None:
        self.kind = _CompareOpKind.OR

    def visit_And(self, node: ast.And) -> None:
        self.kind = _CompareOpKind.AND


class _LiteralContainerItemsProbe(_ShallowNodeProbe):
    """Extract elements of a tuple/set/list/frozenset literal without `isinstance`."""

    def __init__(self) -> None:
        self.items: tuple[ast.expr, ...] | None = None

    def extract(self, node: ast.AST) -> tuple[ast.expr, ...] | None:
        self.items = None
        self.visit(node)
        return self.items

    def visit_Set(self, node: ast.Set) -> None:
        self.items = tuple(node.elts)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.items = tuple(node.elts)

    def visit_List(self, node: ast.List) -> None:
        self.items = tuple(node.elts)

    def visit_Call(self, node: ast.Call) -> None:
        if len(node.args) != 1 or node.keywords:
            return
        callee = _CollapseAstProbe().name_id(node.func)
        if callee in _CONTAINER_CALL_NAMES:
            self.items = _LiteralContainerItemsProbe().extract(node.args[0])


class _EnumMemberAttrProbe(_ShallowNodeProbe):
    """Extract `(enum_local_name, member_name)` from `EnumName.MEMBER` attribute expressions."""

    def __init__(self) -> None:
        self.pair: tuple[str, str] | None = None

    def extract(self, node: ast.AST) -> tuple[str, str] | None:
        self.pair = None
        self.visit(node)
        return self.pair

    def visit_Attribute(self, node: ast.Attribute) -> None:
        owner = _CollapseAstProbe().name_id(node.value)
        if owner is not None:
            self.pair = (owner, node.attr)


class _EnumTestClauseProbe(_ShallowNodeProbe):
    """Parse an `if` test checking one subject expression against members of `enum_local_name`."""

    def __init__(self, enum_local_name: str, valid_members: frozenset[str]) -> None:
        self._enum_name = enum_local_name
        self._valid_members = valid_members
        self.subject_expr: str = ""
        self.members: tuple[str, ...] = ()
        self.negated: bool = False
        self.matched: bool = False

    def parse(self, node: ast.expr) -> tuple[str, tuple[str, ...], bool] | None:
        self.subject_expr = ""
        self.members = ()
        self.negated = False
        self.matched = False
        self.visit(node)
        if not self.matched:
            return None
        if not self.subject_expr or not self.members:
            return None
        return (self.subject_expr, self.members, self.negated)

    def _member_of(self, expr: ast.AST) -> str | None:
        pair = _EnumMemberAttrProbe().extract(expr)
        if pair is None:
            return None
        owner, member = pair
        if owner == self._enum_name and member in self._valid_members:
            return member
        return None

    def visit_Compare(self, node: ast.Compare) -> None:
        if len(node.ops) != 1 or len(node.comparators) != 1:
            return
        op_kind = _CompareOpKindProbe().classify(node.ops[0])
        left = node.left
        right = node.comparators[0]
        if op_kind.is_equality:
            right_m = self._member_of(right)
            if right_m is not None:
                self.subject_expr = _unparse_trimmed(left)
                self.members = (right_m,)
                self.negated = op_kind.is_negated
                self.matched = True
                return
            left_m = self._member_of(left)
            if left_m is not None:
                self.subject_expr = _unparse_trimmed(right)
                self.members = (left_m,)
                self.negated = op_kind.is_negated
                self.matched = True
                return
        if op_kind.is_membership:
            items = _LiteralContainerItemsProbe().extract(right)
            if not items:
                return
            members: list[str] = []
            for item in items:
                m = self._member_of(item)
                if m is None:
                    return
                if m not in members:
                    members.append(m)
            self.subject_expr = _unparse_trimmed(left)
            self.members = tuple(members)
            self.negated = op_kind.is_negated
            self.matched = True

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if _CompareOpKindProbe().classify(node.op) is not _CompareOpKind.OR:
            return
        subject: str | None = None
        members: list[str] = []
        for value in node.values:
            sub = _EnumTestClauseProbe(self._enum_name, self._valid_members).parse(value)
            if sub is None:
                return
            sub_expr, sub_members, sub_neg = sub
            if sub_neg:
                return
            if subject is None:
                subject = sub_expr
            elif subject != sub_expr:
                return
            for m in sub_members:
                if m not in members:
                    members.append(m)
        if subject is not None and members:
            self.subject_expr = subject
            self.members = tuple(members)
            self.negated = False
            self.matched = True


class _MatchPatternProbe(ast.NodeVisitor):
    """Extract matched enum members or wildcard from an `ast.pattern` without `isinstance`."""

    def __init__(self, enum_local_name: str, valid_members: frozenset[str]) -> None:
        self._enum_name = enum_local_name
        self._valid_members = valid_members
        self.members: list[str] = []
        self.is_wildcard: bool = False
        self.supported: bool = True

    def extract(self, pattern: ast.pattern) -> tuple[tuple[str, ...], bool] | None:
        self.members = []
        self.is_wildcard = False
        self.supported = True
        self.visit(pattern)
        if not self.supported:
            return None
        if self.is_wildcard:
            return ((), True)
        if self.members:
            return (tuple(self.members), False)
        return None

    def visit_MatchValue(self, node: ast.MatchValue) -> None:
        pair = _EnumMemberAttrProbe().extract(node.value)
        if pair is None:
            self.supported = False
            return
        owner, member = pair
        if owner != self._enum_name or member not in self._valid_members:
            self.supported = False
            return
        if member not in self.members:
            self.members.append(member)

    def visit_MatchOr(self, node: ast.MatchOr) -> None:
        for sub in node.patterns:
            self.visit(sub)
            if not self.supported or self.is_wildcard:
                self.supported = False
                return

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        inner_pat = node.pattern
        bound_name = node.name
        if inner_pat is None and bound_name is None:
            self.is_wildcard = True
            return
        self.supported = False

    def generic_visit(self, node: ast.AST) -> None:
        self.supported = False


class _StmtClassifier(_ShallowNodeProbe):
    """Classify one statement inside a switch arm or function body without `isinstance`."""

    def __init__(self) -> None:
        self._return_value: ast.expr | None = None
        self.assign_target: str = ""
        self._assign_value: ast.expr | None = None
        self._if_node: ast.If | None = None
        self._match_node: ast.Match | None = None
        self._raise_node: ast.Raise | None = None
        self._dict_node: ast.Dict | None = None
        self.dict_assign_name: str = ""
        self.dict_value_ann: str = ""

    def inspect(self, stmt: ast.stmt) -> _StmtClassifier:
        self.visit(stmt)
        return self

    def inline_value_mode(self) -> tuple[_SwitchMode, ast.expr] | None:
        if self._return_value is not None:
            return (_RETURN_SWITCH_MODE, self._return_value)
        if self._assign_value is not None:
            return (_ASSIGN_SWITCH_MODE, self._assign_value)
        return None

    def extract_return_value(self) -> ast.expr | None:
        return self._return_value

    def extract_raise(self) -> ast.Raise | None:
        return self._raise_node

    def extract_if(self) -> ast.If | None:
        return self._if_node

    def extract_match(self) -> ast.Match | None:
        return self._match_node

    def dict_table_node(self) -> ast.Dict | None:
        if self.dict_assign_name:
            return self._dict_node
        return None

    def visit_Return(self, node: ast.Return) -> None:
        self._return_value = node.value

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        tname = _CollapseAstProbe().name_id(node.targets[0])
        if tname is None:
            return
        self.assign_target = tname
        self._assign_value = node.value
        extracted = _DictLiteralProbe().extract(node.value)
        if extracted is not None:
            self._dict_node = extracted
            self.dict_assign_name = tname

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        tname = _CollapseAstProbe().name_id(node.target)
        val = node.value
        if tname is None or val is None:
            return
        self.assign_target = tname
        self._assign_value = val
        extracted = _DictLiteralProbe().extract(val)
        if extracted is not None:
            self._dict_node = extracted
            self.dict_assign_name = tname
            self.dict_value_ann = _extract_mapping_value_annotation(node.annotation)

    def visit_If(self, node: ast.If) -> None:
        self._if_node = node

    def visit_Match(self, node: ast.Match) -> None:
        self._match_node = node

    def visit_Raise(self, node: ast.Raise) -> None:
        self._raise_node = node


class _DictLiteralProbe(_ShallowNodeProbe):
    """Unwrap `{...}` or `MappingProxyType({...})` / `dict({...})` into an `ast.Dict`."""

    def __init__(self) -> None:
        self.dict_node: ast.Dict | None = None

    def extract(self, node: ast.AST) -> ast.Dict | None:
        self.dict_node = None
        self.visit(node)
        return self.dict_node

    def visit_Dict(self, node: ast.Dict) -> None:
        self.dict_node = node

    def visit_Call(self, node: ast.Call) -> None:
        if len(node.args) != 1 or node.keywords:
            return
        callee = _CollapseAstProbe().name_id(node.func)
        if callee in _DICT_WRAPPER_CALL_NAMES:
            self.visit(node.args[0])


class _MappingAnnValueProbe(_ShallowNodeProbe):
    """Extract `V` from `dict[K, V]` / `Mapping[K, V]` / `ClassVar[Mapping[K, V]]`."""

    def __init__(self) -> None:
        self._value_ann: str = ""

    def extract(self, node: ast.AST) -> str:
        self._value_ann = ""
        self.visit(node)
        return self._value_ann

    def visit_Subscript(self, node: ast.Subscript) -> None:
        base = _CollapseAstProbe().name_id(node.value) or ""
        if base in _MAPPING_WRAPPER_NAMES:
            self.visit(node.slice)
            return
        if base not in _MAPPING_TYPE_NAMES:
            return
        pair_items = _LiteralContainerItemsProbe().extract(node.slice)
        if pair_items is not None and len(pair_items) == 2:
            self._value_ann = _unparse_trimmed(pair_items[1])


def _extract_mapping_value_annotation(annotation: ast.AST) -> str:
    return _MappingAnnValueProbe().extract(annotation)


class _ExprShapeProbe(_ShallowNodeProbe):
    """Detect inline enum switch expressions (`IfExp`, inline dict subscript/get, bool test)."""

    def __init__(self, enum_local_name: str, valid_members: frozenset[str]) -> None:
        self._enum_name = enum_local_name
        self._valid_members = valid_members
        self.if_exp: ast.IfExp | None = None
        self.inline_dict: ast.Dict | None = None
        self.inline_dict_subj: ast.expr | None = None
        self.inline_dict_default: ast.expr | None = None
        self.bool_clause: tuple[str, tuple[str, ...], bool] | None = None

    def inspect(self, expr: ast.expr) -> _ExprShapeProbe:
        self.visit(expr)
        return self

    def inline_dict_lookup(self) -> tuple[ast.Dict, ast.expr, ast.expr | None] | None:
        if self.inline_dict is not None and self.inline_dict_subj is not None:
            return (self.inline_dict, self.inline_dict_subj, self.inline_dict_default)
        return None

    def matches_inline_switch_expr(self) -> bool:
        if self.if_exp is not None:
            return _EnumTestClauseProbe(self._enum_name, self._valid_members).parse(self.if_exp.test) is not None
        return self.inline_dict_lookup() is not None or self.bool_clause is not None

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.if_exp = node

    def visit_Subscript(self, node: ast.Subscript) -> None:
        extracted = _DictLiteralProbe().extract(node.value)
        if extracted is not None:
            self.inline_dict = extracted
            self.inline_dict_subj = node.slice

    def visit_Call(self, node: ast.Call) -> None:
        if node.keywords or len(node.args) not in {1, 2}:
            return
        attr_node = _AttrAccessProbe().extract(node.func)
        if attr_node is None or attr_node.attr != "get":
            return
        extracted = _DictLiteralProbe().extract(attr_node.value)
        if extracted is None:
            return
        self.inline_dict = extracted
        self.inline_dict_subj = node.args[0]
        self.inline_dict_default = node.args[1] if len(node.args) == 2 else None

    def visit_Compare(self, node: ast.Compare) -> None:
        self.bool_clause = _EnumTestClauseProbe(self._enum_name, self._valid_members).parse(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        self.bool_clause = _EnumTestClauseProbe(self._enum_name, self._valid_members).parse(node)


class _AttrAccessProbe(_ShallowNodeProbe):
    """Return `node` iff it is an `ast.Attribute`."""

    def __init__(self) -> None:
        self.node: ast.Attribute | None = None

    def extract(self, expr: ast.AST) -> ast.Attribute | None:
        self.node = None
        self.visit(expr)
        return self.node

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.node = node


class _BoolConstantProbe(_ShallowNodeProbe):
    """Check whether an expression is literally `True` or `False`."""

    def __init__(self) -> None:
        self.value: bool | None = None

    def extract(self, expr: ast.AST) -> bool | None:
        self.value = None
        self.visit(expr)
        return self.value

    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value is True:
            self.value = True
        elif node.value is False:
            self.value = False


class _ArmSafetyAndDepsCollector(ast.NodeVisitor):
    """Collect free variable loads, local writes, and forbidden control flow in arm expressions."""

    def __init__(self) -> None:
        self.loaded_names: list[str] = []
        self._loaded_seen: set[str] = set()
        self.stored_names: set[str] = set()
        self.forbidden_reason: str = ""

    def scan(self, node: ast.AST) -> None:
        self.visit(node)

    def _flag(self, reason: str) -> None:
        if not self.forbidden_reason:
            self.forbidden_reason = reason

    def visit_Name(self, node: ast.Name) -> None:
        if _CtxKindProbe().is_load_ctx(node.ctx):
            if node.id not in self._loaded_seen:
                self._loaded_seen.add(node.id)
                self.loaded_names.append(node.id)
        else:
            self.stored_names.add(node.id)

    def visit_Yield(self, node: ast.Yield) -> None:
        self._flag("arm contains `yield`")

    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:
        self._flag("arm contains `yield from`")

    def visit_Await(self, node: ast.Await) -> None:
        self._flag("arm contains `await`")

    def visit_Break(self, node: ast.Break) -> None:
        self._flag("arm contains `break`")

    def visit_Continue(self, node: ast.Continue) -> None:
        self._flag("arm contains `continue`")

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self._flag("arm contains `nonlocal`")

    def visit_Global(self, node: ast.Global) -> None:
        self._flag("arm contains `global`")

    def visit_Call(self, node: ast.Call) -> None:
        callee = _CollapseAstProbe().name_id(node.func)
        if callee == "super":
            self._flag("arm calls `super()`")
        self.generic_visit(node)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._scan_comprehension_elt(node.generators, node.elt)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._scan_comprehension_elt(node.generators, node.elt)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._scan_comprehension_elt(node.generators, node.elt)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._scan_comprehension_parts(node.generators, (node.key, node.value))

    def visit_Lambda(self, node: ast.Lambda) -> None:
        bound = _arg_names(node.args)
        sub = _ArmSafetyAndDepsCollector()
        sub.scan(node.body)
        if sub.forbidden_reason:
            self._flag(sub.forbidden_reason)
        for name in sub.loaded_names:
            if name not in bound and name not in self._loaded_seen:
                self._loaded_seen.add(name)
                self.loaded_names.append(name)

    def _scan_comprehension_elt(
        self,
        generators: Sequence[ast.comprehension],
        elt: ast.AST,
    ) -> None:
        self._scan_comprehension_parts(generators, (elt,))

    def _scan_comprehension_parts(
        self,
        generators: Sequence[ast.comprehension],
        elts: Sequence[ast.AST],
    ) -> None:
        bound: set[str] = set()
        for gen in generators:
            sub_iter = _ArmSafetyAndDepsCollector()
            sub_iter.scan(gen.iter)
            if sub_iter.forbidden_reason:
                self._flag(sub_iter.forbidden_reason)
            for name in sub_iter.loaded_names:
                if name not in bound and name not in self._loaded_seen:
                    self._loaded_seen.add(name)
                    self.loaded_names.append(name)
            tgt = _ArmSafetyAndDepsCollector()
            tgt.scan(gen.target)
            bound.update(tgt.stored_names)
            for cond in gen.ifs:
                sub_if = _ArmSafetyAndDepsCollector()
                sub_if.scan(cond)
                if sub_if.forbidden_reason:
                    self._flag(sub_if.forbidden_reason)
                for name in sub_if.loaded_names:
                    if name not in bound and name not in self._loaded_seen:
                        self._loaded_seen.add(name)
                        self.loaded_names.append(name)
        for elt in elts:
            sub_elt = _ArmSafetyAndDepsCollector()
            sub_elt.scan(elt)
            if sub_elt.forbidden_reason:
                self._flag(sub_elt.forbidden_reason)
            for name in sub_elt.loaded_names:
                if name not in bound and name not in self._loaded_seen:
                    self._loaded_seen.add(name)
                    self.loaded_names.append(name)


class _CtxKindProbe(_ShallowNodeProbe):
    """Distinguish `ast.Load` from store/del contexts without `isinstance`."""

    def __init__(self) -> None:
        self._is_load: bool = False

    def is_load_ctx(self, ctx: ast.expr_context) -> bool:
        self._is_load = False
        self.visit(ctx)
        return self._is_load

    def visit_Load(self, node: ast.Load) -> None:
        self._is_load = True


def _arg_names(args: ast.arguments) -> set[str]:
    names: set[str] = {
        arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)
    }
    vararg = args.vararg
    if vararg is not None:
        names.add(vararg.arg)
    kwarg = args.kwarg
    if kwarg is not None:
        names.add(kwarg.arg)
    return names


def _arg_annotations(args: ast.arguments) -> dict[str, str]:
    anns: dict[str, str] = {}
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        ann = arg.annotation
        if ann is not None:
            anns[arg.arg] = _unparse_trimmed(ann)
    return anns


class _EnclosingScopeFinder(ast.NodeVisitor):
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
        if self.body_list is None or self.stmt_index < 0:
            return None
        return (self.body_list, self.stmt_index)

    def is_in_function(self) -> bool:
        return self.enclosing_fn is not None

    def enclosing_fn_name(self) -> str:
        fn = self.enclosing_fn
        return fn.name if fn is not None else ""

    def spans_whole_enclosing_fn(
        self,
        body: list[ast.stmt],
        start_idx: int,
        end_idx: int,
    ) -> bool:
        fn = self.enclosing_fn
        if fn is None or body is not fn.body:
            return False
        return start_idx == 0 and end_idx == len(body) - 1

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
                    ret_node = fn.returns
                    if ret_node is not None:
                        self.fn_return_ann = _unparse_trimmed(ret_node)
                if self._class_stack:
                    self.enclosing_class = self._class_stack[-1]
                return True
            if s_start <= self._target_line <= s_end:
                if self._descend(stmt):
                    return True
        return False

    def _descend(self, stmt: ast.stmt) -> bool:
        desc = _BodyDescender(self)
        desc.visit(stmt)
        return desc.found


class _BodyDescender(ast.NodeVisitor):
    """Descend into compound statement bodies without `isinstance`."""

    def __init__(self, finder: _EnclosingScopeFinder) -> None:
        self._finder = finder
        self.found: bool = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._finder._fn_stack.append((node, False))
        self.found = self._finder._scan_body(node.body)
        self._finder._fn_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._finder._fn_stack.append((node, True))
        self.found = self._finder._scan_body(node.body)
        self._finder._fn_stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._finder._class_stack.append(node)
        self.found = self._finder._scan_body(node.body)
        self._finder._class_stack.pop()

    def visit_If(self, node: ast.If) -> None:
        self.found = self._finder._scan_body(node.body) or self._finder._scan_body(node.orelse)

    def visit_For(self, node: ast.For) -> None:
        self.found = self._finder._scan_body(node.body) or self._finder._scan_body(node.orelse)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.found = self._finder._scan_body(node.body) or self._finder._scan_body(node.orelse)

    def visit_While(self, node: ast.While) -> None:
        self.found = self._finder._scan_body(node.body) or self._finder._scan_body(node.orelse)

    def visit_With(self, node: ast.With) -> None:
        self.found = self._finder._scan_body(node.body)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self.found = self._finder._scan_body(node.body)

    def visit_Try(self, node: ast.Try) -> None:
        if self._finder._scan_body(node.body):
            self.found = True
            return
        for handler in node.handlers:
            if self._finder._scan_body(handler.body):
                self.found = True
                return
        self.found = self._finder._scan_body(node.orelse) or self._finder._scan_body(
            node.finalbody
        )

    def visit_TryStar(self, node: ast.TryStar) -> None:
        if self._finder._scan_body(node.body):
            self.found = True
            return
        for handler in node.handlers:
            if self._finder._scan_body(handler.body):
                self.found = True
                return
        self.found = self._finder._scan_body(node.orelse) or self._finder._scan_body(
            node.finalbody
        )

    def visit_Match(self, node: ast.Match) -> None:
        for case in node.cases:
            if self._finder._scan_body(case.body):
                self.found = True
                return


class _LocalBindCollector(NonNestedScopeVisitor):
    """Collect names bound locally inside one function without entering nested scopes."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.names.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.names.add(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.names.add(node.name)

    def visit_Name(self, node: ast.Name) -> None:
        if not _CtxKindProbe().is_load_ctx(node.ctx):
            self.names.add(node.id)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.names.add(node.name)
        self.generic_visit(node)


def _collect_function_local_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names = _arg_names(fn.args)
    col = _LocalBindCollector()
    for stmt in fn.body:
        col.visit(stmt)
    names.update(col.names)
    return names


class _EnumMembersCollector(NonNestedScopeVisitor):
    """Extract declared Enum member names from a `class E(Enum):` body."""

    def __init__(self) -> None:
        self.members: list[str] = []

    def collect(self, class_node: ast.ClassDef) -> tuple[str, ...]:
        self.members = []
        for stmt in class_node.body:
            self.visit(stmt)
        return tuple(self.members)

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        name = _CollapseAstProbe().name_id(node.targets[0])
        if name is not None and not name.startswith("_"):
            self.members.append(name)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        val = node.value
        if val is None:
            return
        name = _CollapseAstProbe().name_id(node.target)
        if name is not None and not name.startswith("_"):
            self.members.append(name)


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
        arm_bool = _BoolConstantProbe().extract(arm_val)
        def_bool = _BoolConstantProbe().extract(def_val)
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


class _DictTableUsageRewriter(ast.NodeVisitor):
    """Find all reads of a module-level constant dict `TABLE[x]` / `TABLE.get(x)` across a module."""

    def __init__(
        self,
        table_name: str,
        method_name: str,
        exhaustive: bool,
        decl_line: int,
        decl_end_line: int,
    ) -> None:
        self._table_name = table_name
        self._method_name = method_name
        self._exhaustive = exhaustive
        self._decl_line = decl_line
        self._decl_end_line = decl_end_line
        self.replacements: list[_TextSpanEdit] = []
        self.unrewritten_refs: list[int] = []
        self._handled_name_ids: set[int] = set()

    def _record_lookup(self, node: ast.expr, subject_expr: str) -> None:
        end_col = node.end_col_offset
        if node.end_lineno == node.lineno and end_col is not None:
            self.replacements.append(
                _TextSpanEdit(
                    lineno=node.lineno,
                    col_offset=node.col_offset,
                    end_col_offset=end_col,
                    replacement=f"{subject_expr}.{self._method_name}",
                )
            )

    def visit_Subscript(self, node: ast.Subscript) -> None:
        owner = _CollapseAstProbe().name_id(node.value)
        if owner == self._table_name and _CtxKindProbe().is_load_ctx(node.ctx):
            self._handled_name_ids.add(id(node.value))
            subj = _unparse_trimmed(node.slice)
            self.visit(node.slice)
            self._record_lookup(node, subj)
            return
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if not self._exhaustive:
            self.generic_visit(node)
            return
        if len(node.args) != 1 or node.keywords:
            self.generic_visit(node)
            return
        attr_node = _AttrAccessProbe().extract(node.func)
        if attr_node is None or attr_node.attr != "get":
            self.generic_visit(node)
            return
        if _CollapseAstProbe().name_id(attr_node.value) != self._table_name:
            self.generic_visit(node)
            return
        self._handled_name_ids.add(id(attr_node.value))
        subj = _unparse_trimmed(node.args[0])
        self.visit(node.args[0])
        self._record_lookup(node, subj)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id != self._table_name:
            return
        if id(node) in self._handled_name_ids:
            return
        if self._decl_line <= node.lineno <= self._decl_end_line:
            return
        self.unrewritten_refs.append(node.lineno)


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
        pair = _EnumMemberAttrProbe().extract(key)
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
    cls = _StmtClassifier().inspect(body[0])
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
    shape = _ExprShapeProbe(enum_local_name, valid_members).inspect(expr)
    start_ln = statement_start_line(stmt)
    end_ln = stmt.end_lineno or stmt.lineno
    if_exp = shape.if_exp
    if if_exp is not None:
        parsed = _EnumTestClauseProbe(enum_local_name, valid_members).parse(if_exp.test)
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

    cls = _StmtClassifier().inspect(stmt)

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
        parsed = _MatchPatternProbe(enum_local_name, valid_members).extract(case.pattern)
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
        next_cls = _StmtClassifier().inspect(body[cursor])
        next_if = next_cls.extract_if()
        if next_if is not None:
            if next_if.orelse:
                break
            parsed = _EnumTestClauseProbe(enum_local_name, valid_members).parse(next_if.test)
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
        parsed = _EnumTestClauseProbe(enum_local_name, valid_members).parse(cur.test)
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
                _StmtClassifier().inspect(cur.orelse[0]).extract_if()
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
    collector = _ArmSafetyAndDepsCollector()
    for node in spec.all_body_nodes():
        collector.scan(node)

    if collector.forbidden_reason:
        raise NeedsInput(
            f"Cannot push enum switch at line {spec.start_line}: {collector.forbidden_reason}.",
            NeededInput.PROOF,
        )

    captured_params: list[str] = []
    needed_imports: list[str] = []
    needed_import_seen: set[str] = set()
    same_file = consumer_parsed.file_path == enum_cls.file_path
    ignored_names = _BUILTIN_NAMES | {enum_local_name, enum_cls.facts.simple_name}

    for name in collector.loaded_names:
        if name in ignored_names:
            continue
        if name in spec.fn_local_names:
            if name in collector.stored_names:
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
    col = _ArmSafetyAndDepsCollector()
    col.scan(expr)
    for name in col.loaded_names:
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

    consumer_file_path: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    switch_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    method_name: str = codemod_payload_field(EmptyDefaultStringPayloadValueCodec(), default="")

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

        valid_members = frozenset(_EnumMembersCollector().collect(enum_cls.node))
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
        rewriter = _DictTableUsageRewriter(
            table_name=local_table_name,
            method_name=method_name,
            exhaustive=exhaustive,
            decl_line=spec.start_line if is_owner_mod else -1,
            decl_end_line=spec.end_line if is_owner_mod else -1,
        )
        rewriter.visit(mod_tree)
        if rewriter.unrewritten_refs:
            any_unrewritten = True
        if rewriter.replacements:
            total_rewrites += len(rewriter.replacements)
            edits.extend(
                _coalesce_line_span_edits(
                    parsed.file_path,
                    parsed.source,
                    rewriter.replacements,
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
        if _EnumTestClauseProbe(self._enum_name, self._valid_members).parse(node.test) is not None:
            self._add(node.lineno)
            return
        self.generic_visit(node)

    def visit_Match(self, node: ast.Match) -> None:
        for case in node.cases:
            if _MatchPatternProbe(self._enum_name, self._valid_members).extract(case.pattern) is not None:
                self._add(node.lineno)
                return
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        ret_val = node.value
        if ret_val is None:
            return
        shape = _ExprShapeProbe(self._enum_name, self._valid_members).inspect(ret_val)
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
    valid_members = frozenset(_EnumMembersCollector().collect(enum_cls.node))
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
            cls = _StmtClassifier().inspect(stmt)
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
        if _EnumTestClauseProbe(self._enum_name, self._valid_members).parse(node.test) is not None:
            self._add_candidate(node.lineno)
            return
        self.generic_visit(node)

    def visit_Match(self, node: ast.Match) -> None:
        for case in node.cases:
            if _MatchPatternProbe(self._enum_name, self._valid_members).extract(case.pattern) is not None:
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
